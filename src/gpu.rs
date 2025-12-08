use crate::{GrindConfig, GrindResult};
use crossbeam_channel::Sender;
use cudarc::driver::{CudaDevice, CudaSlice, LaunchAsync, LaunchConfig};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use rand::rngs::SmallRng;
use rand::{RngCore, SeedableRng};

/// Full Ed25519 GPU Implementation
/// 
/// This implements complete Ed25519 public key derivation on GPU:
/// 1. SHA-512 hashing of seed
/// 2. Scalar clamping  
/// 3. Fixed-base scalar multiplication on twisted Edwards curve
/// 4. Point compression to get public key
/// 5. Base58 encoding
/// 6. Prefix/suffix matching
///
/// Field: F_p where p = 2^255 - 19
/// Curve: -x^2 + y^2 = 1 + d*x^2*y^2 (twisted Edwards)
/// d = -121665/121666
/// Base point B has order L = 2^252 + 27742317777372353535851937790883648493

pub const CUDA_ED25519_KERNEL: &str = r#"
// =============================================================================
// FULL ED25519 GPU IMPLEMENTATION
// =============================================================================

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

// Field element: 5 limbs of 51 bits each (radix 2^51)
struct Fe {
    u64 v[5];
};

// Extended point (X:Y:Z:T) where x=X/Z, y=Y/Z, xy=T/Z
struct GeP3 {
    Fe X, Y, Z, T;
};

// =============================================================================
// CONSTANTS
// =============================================================================

// 2*d where d = -121665/121666 mod p
__device__ __constant__ u64 D2[5] = {
    0x69B9426B2F159, 0x35050762ADD7A, 0x3CF44C0038052, 0x6738CC7407977, 0x2406D9DC56DFF
};

// Base point in canonical little-endian byte representation
__device__ __constant__ u8 BASE_X_BYTES[32] = {
    0x1a, 0xd5, 0x25, 0x8f, 0x60, 0x2d, 0x56, 0xc9,
    0xb2, 0xa7, 0x25, 0x95, 0x60, 0xc7, 0x2c, 0x69,
    0x5c, 0xdc, 0xd6, 0xfd, 0x31, 0xe2, 0xa4, 0xc0,
    0xfe, 0x53, 0x6e, 0xcd, 0xd3, 0x36, 0x69, 0x21
};

__device__ __constant__ u8 BASE_Y_BYTES[32] = {
    0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66
};

// SHA-512 constants
__device__ __constant__ u64 SHA512_K[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

// Base58 alphabet
__device__ __constant__ char BASE58_ALPHABET[58] = {
    '1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z',
    'a','b','c','d','e','f','g','h','i','j','k','m','n','o','p','q','r','s','t','u','v','w','x','y','z'
};

// =============================================================================
// SHA-512 IMPLEMENTATION
// =============================================================================

__device__ __forceinline__ u64 rotr64(u64 x, int n) {
    return (x >> n) | (x << (64 - n));
}

__device__ __forceinline__ u64 Ch(u64 x, u64 y, u64 z) { return (x & y) ^ (~x & z); }
__device__ __forceinline__ u64 Maj(u64 x, u64 y, u64 z) { return (x & y) ^ (x & z) ^ (y & z); }
__device__ __forceinline__ u64 Sigma0(u64 x) { return rotr64(x, 28) ^ rotr64(x, 34) ^ rotr64(x, 39); }
__device__ __forceinline__ u64 Sigma1(u64 x) { return rotr64(x, 14) ^ rotr64(x, 18) ^ rotr64(x, 41); }
__device__ __forceinline__ u64 sigma0(u64 x) { return rotr64(x, 1) ^ rotr64(x, 8) ^ (x >> 7); }
__device__ __forceinline__ u64 sigma1(u64 x) { return rotr64(x, 19) ^ rotr64(x, 61) ^ (x >> 6); }

// SHA-512 round constants in device memory  
__device__ const u64 SHA512_K_DEV[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

__device__ void sha512_32(const u8* input, u8* output) {
    u64 H[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    
    u64 W[80];
    
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        W[i] = ((u64)input[i*8] << 56) | ((u64)input[i*8+1] << 48) |
               ((u64)input[i*8+2] << 40) | ((u64)input[i*8+3] << 32) |
               ((u64)input[i*8+4] << 24) | ((u64)input[i*8+5] << 16) |
               ((u64)input[i*8+6] << 8) | (u64)input[i*8+7];
    }
    
    W[4] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 5; i < 15; i++) W[i] = 0;
    W[15] = 256;
    
    #pragma unroll
    for (int i = 16; i < 80; i++) {
        W[i] = sigma1(W[i-2]) + W[i-7] + sigma0(W[i-15]) + W[i-16];
    }
    
    u64 a = H[0], b = H[1], c = H[2], d = H[3];
    u64 e = H[4], f = H[5], g = H[6], h = H[7];
    
    #pragma unroll
    for (int i = 0; i < 80; i++) {
        u64 T1 = h + Sigma1(e) + Ch(e, f, g) + SHA512_K_DEV[i] + W[i];
        u64 T2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + T1;
        d = c; c = b; b = a; a = T1 + T2;
    }
    
    H[0] += a; H[1] += b; H[2] += c; H[3] += d;
    H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        output[i*8] = (u8)(H[i] >> 56);
        output[i*8+1] = (u8)(H[i] >> 48);
        output[i*8+2] = (u8)(H[i] >> 40);
        output[i*8+3] = (u8)(H[i] >> 32);
        output[i*8+4] = (u8)(H[i] >> 24);
        output[i*8+5] = (u8)(H[i] >> 16);
        output[i*8+6] = (u8)(H[i] >> 8);
        output[i*8+7] = (u8)H[i];
    }
}

// =============================================================================
// FIELD ARITHMETIC (mod p = 2^255 - 19)
// =============================================================================

__device__ __forceinline__ void fe_copy(Fe* r, const Fe* a) {
    #pragma unroll
    for (int i = 0; i < 5; i++) r->v[i] = a->v[i];
}

__device__ __forceinline__ void fe_0(Fe* r) {
    #pragma unroll
    for (int i = 0; i < 5; i++) r->v[i] = 0;
}

__device__ __forceinline__ void fe_1(Fe* r) {
    r->v[0] = 1;
    r->v[1] = r->v[2] = r->v[3] = r->v[4] = 0;
}

__device__ void fe_frombytes(Fe* r, const u8* s) {
    u64 h0 = (u64)s[0] | ((u64)s[1] << 8) | ((u64)s[2] << 16) | ((u64)s[3] << 24) |
             ((u64)s[4] << 32) | ((u64)s[5] << 40) | ((u64)(s[6] & 0x07) << 48);
    u64 h1 = ((u64)s[6] >> 3) | ((u64)s[7] << 5) | ((u64)s[8] << 13) | ((u64)s[9] << 21) |
             ((u64)s[10] << 29) | ((u64)s[11] << 37) | ((u64)(s[12] & 0x3F) << 45);
    u64 h2 = ((u64)s[12] >> 6) | ((u64)s[13] << 2) | ((u64)s[14] << 10) | ((u64)s[15] << 18) |
             ((u64)s[16] << 26) | ((u64)s[17] << 34) | ((u64)s[18] << 42) | ((u64)(s[19] & 0x01) << 50);
    u64 h3 = ((u64)s[19] >> 1) | ((u64)s[20] << 7) | ((u64)s[21] << 15) | ((u64)s[22] << 23) |
             ((u64)s[23] << 31) | ((u64)s[24] << 39) | ((u64)(s[25] & 0x0F) << 47);
    u64 h4 = ((u64)s[25] >> 4) | ((u64)s[26] << 4) | ((u64)s[27] << 12) | ((u64)s[28] << 20) |
             ((u64)s[29] << 28) | ((u64)s[30] << 36) | ((u64)s[31] << 44);
    r->v[0] = h0; r->v[1] = h1; r->v[2] = h2; r->v[3] = h3; r->v[4] = h4;
}

__device__ void fe_tobytes(u8* s, const Fe* h) {
    u64 h0 = h->v[0], h1 = h->v[1], h2 = h->v[2], h3 = h->v[3], h4 = h->v[4];
    u64 q;
    
    // Compute q = floor((h + 19) / 2^255) - don't modify h0-h4 during this!
    q = (h0 + 19) >> 51;
    q = (h1 + q) >> 51;
    q = (h2 + q) >> 51;
    q = (h3 + q) >> 51;
    q = (h4 + q) >> 51;
    
    // Reduce: h -= q*p = h + 19*q (since p = 2^255 - 19)
    h0 += 19 * q;
    
    q = h0 >> 51; h0 &= 0x7FFFFFFFFFFFF;
    h1 += q; q = h1 >> 51; h1 &= 0x7FFFFFFFFFFFF;
    h2 += q; q = h2 >> 51; h2 &= 0x7FFFFFFFFFFFF;
    h3 += q; q = h3 >> 51; h3 &= 0x7FFFFFFFFFFFF;
    h4 += q; h4 &= 0x7FFFFFFFFFFFF;
    
    s[0] = (u8)h0; s[1] = (u8)(h0 >> 8); s[2] = (u8)(h0 >> 16); s[3] = (u8)(h0 >> 24);
    s[4] = (u8)(h0 >> 32); s[5] = (u8)(h0 >> 40);
    s[6] = (u8)((h0 >> 48) | (h1 << 3)); s[7] = (u8)(h1 >> 5);
    s[8] = (u8)(h1 >> 13); s[9] = (u8)(h1 >> 21); s[10] = (u8)(h1 >> 29); s[11] = (u8)(h1 >> 37);
    s[12] = (u8)((h1 >> 45) | (h2 << 6)); s[13] = (u8)(h2 >> 2);
    s[14] = (u8)(h2 >> 10); s[15] = (u8)(h2 >> 18); s[16] = (u8)(h2 >> 26);
    s[17] = (u8)(h2 >> 34); s[18] = (u8)(h2 >> 42);
    s[19] = (u8)((h2 >> 50) | (h3 << 1)); s[20] = (u8)(h3 >> 7);
    s[21] = (u8)(h3 >> 15); s[22] = (u8)(h3 >> 23); s[23] = (u8)(h3 >> 31); s[24] = (u8)(h3 >> 39);
    s[25] = (u8)((h3 >> 47) | (h4 << 4)); s[26] = (u8)(h4 >> 4);
    s[27] = (u8)(h4 >> 12); s[28] = (u8)(h4 >> 20); s[29] = (u8)(h4 >> 28);
    s[30] = (u8)(h4 >> 36); s[31] = (u8)(h4 >> 44);
}

__device__ __forceinline__ void fe_add(Fe* r, const Fe* a, const Fe* b) {
    #pragma unroll
    for (int i = 0; i < 5; i++) r->v[i] = a->v[i] + b->v[i];
}

__device__ __forceinline__ void fe_sub(Fe* r, const Fe* a, const Fe* b) {
    r->v[0] = a->v[0] + 0xFFFFFFFFFFFDA - b->v[0];
    r->v[1] = a->v[1] + 0xFFFFFFFFFFFFE - b->v[1];
    r->v[2] = a->v[2] + 0xFFFFFFFFFFFFE - b->v[2];
    r->v[3] = a->v[3] + 0xFFFFFFFFFFFFE - b->v[3];
    r->v[4] = a->v[4] + 0xFFFFFFFFFFFFE - b->v[4];
}

__device__ __forceinline__ void fe_neg(Fe* r, const Fe* a) {
    r->v[0] = 0xFFFFFFFFFFFDA - a->v[0];
    r->v[1] = 0xFFFFFFFFFFFFE - a->v[1];
    r->v[2] = 0xFFFFFFFFFFFFE - a->v[2];
    r->v[3] = 0xFFFFFFFFFFFFE - a->v[3];
    r->v[4] = 0xFFFFFFFFFFFFE - a->v[4];
}

__device__ void fe_mul(Fe* r, const Fe* a, const Fe* b) {
    u64 a0 = a->v[0], a1 = a->v[1], a2 = a->v[2], a3 = a->v[3], a4 = a->v[4];
    u64 b0 = b->v[0], b1 = b->v[1], b2 = b->v[2], b3 = b->v[3], b4 = b->v[4];
    u64 b1_19 = 19 * b1, b2_19 = 19 * b2, b3_19 = 19 * b3, b4_19 = 19 * b4;
    
    __uint128_t t0 = (__uint128_t)a0 * b0 + (__uint128_t)a4 * b1_19 + (__uint128_t)a3 * b2_19 + 
                     (__uint128_t)a2 * b3_19 + (__uint128_t)a1 * b4_19;
    __uint128_t t1 = (__uint128_t)a1 * b0 + (__uint128_t)a0 * b1 + (__uint128_t)a4 * b2_19 + 
                     (__uint128_t)a3 * b3_19 + (__uint128_t)a2 * b4_19;
    __uint128_t t2 = (__uint128_t)a2 * b0 + (__uint128_t)a1 * b1 + (__uint128_t)a0 * b2 + 
                     (__uint128_t)a4 * b3_19 + (__uint128_t)a3 * b4_19;
    __uint128_t t3 = (__uint128_t)a3 * b0 + (__uint128_t)a2 * b1 + (__uint128_t)a1 * b2 + 
                     (__uint128_t)a0 * b3 + (__uint128_t)a4 * b4_19;
    __uint128_t t4 = (__uint128_t)a4 * b0 + (__uint128_t)a3 * b1 + (__uint128_t)a2 * b2 + 
                     (__uint128_t)a1 * b3 + (__uint128_t)a0 * b4;
    
    t1 += (u64)(t0 >> 51); r->v[0] = (u64)t0 & 0x7FFFFFFFFFFFF;
    t2 += (u64)(t1 >> 51); r->v[1] = (u64)t1 & 0x7FFFFFFFFFFFF;
    t3 += (u64)(t2 >> 51); r->v[2] = (u64)t2 & 0x7FFFFFFFFFFFF;
    t4 += (u64)(t3 >> 51); r->v[3] = (u64)t3 & 0x7FFFFFFFFFFFF;
    u64 c = (u64)(t4 >> 51); r->v[4] = (u64)t4 & 0x7FFFFFFFFFFFF;
    r->v[0] += c * 19;
    c = r->v[0] >> 51; r->v[0] &= 0x7FFFFFFFFFFFF; r->v[1] += c;
}

__device__ void fe_sq(Fe* r, const Fe* a) {
    u64 a0 = a->v[0], a1 = a->v[1], a2 = a->v[2], a3 = a->v[3], a4 = a->v[4];
    u64 a0_2 = 2 * a0, a1_2 = 2 * a1, a2_2 = 2 * a2, a3_2 = 2 * a3;
    u64 a1_38 = 38 * a1, a2_38 = 38 * a2, a3_38 = 38 * a3, a4_19 = 19 * a4;
    
    __uint128_t t0 = (__uint128_t)a0 * a0 + (__uint128_t)a1_38 * a4 + (__uint128_t)a2_38 * a3;
    __uint128_t t1 = (__uint128_t)a0_2 * a1 + (__uint128_t)a2_38 * a4 + (__uint128_t)19 * a3 * a3;
    __uint128_t t2 = (__uint128_t)a0_2 * a2 + (__uint128_t)a1 * a1 + (__uint128_t)a3_38 * a4;
    __uint128_t t3 = (__uint128_t)a0_2 * a3 + (__uint128_t)a1_2 * a2 + (__uint128_t)a4_19 * a4;
    __uint128_t t4 = (__uint128_t)a0_2 * a4 + (__uint128_t)a1_2 * a3 + (__uint128_t)a2 * a2;
    
    t1 += (u64)(t0 >> 51); r->v[0] = (u64)t0 & 0x7FFFFFFFFFFFF;
    t2 += (u64)(t1 >> 51); r->v[1] = (u64)t1 & 0x7FFFFFFFFFFFF;
    t3 += (u64)(t2 >> 51); r->v[2] = (u64)t2 & 0x7FFFFFFFFFFFF;
    t4 += (u64)(t3 >> 51); r->v[3] = (u64)t3 & 0x7FFFFFFFFFFFF;
    u64 c = (u64)(t4 >> 51); r->v[4] = (u64)t4 & 0x7FFFFFFFFFFFF;
    r->v[0] += c * 19;
    c = r->v[0] >> 51; r->v[0] &= 0x7FFFFFFFFFFFF; r->v[1] += c;
}

__device__ void fe_sq_n(Fe* r, const Fe* a, int n) {
    fe_sq(r, a);
    for (int i = 1; i < n; i++) fe_sq(r, r);
}

__device__ void fe_invert(Fe* r, const Fe* z) {
    Fe t0, t1, t2, t3;
    
    fe_sq(&t0, z);
    fe_sq_n(&t1, &t0, 2);
    fe_mul(&t1, z, &t1);
    fe_mul(&t0, &t0, &t1);
    fe_sq(&t2, &t0);
    fe_mul(&t1, &t1, &t2);
    fe_sq_n(&t2, &t1, 5);
    fe_mul(&t1, &t2, &t1);
    fe_sq_n(&t2, &t1, 10);
    fe_mul(&t2, &t2, &t1);
    fe_sq_n(&t3, &t2, 20);
    fe_mul(&t2, &t3, &t2);
    fe_sq_n(&t2, &t2, 10);
    fe_mul(&t1, &t2, &t1);
    fe_sq_n(&t2, &t1, 50);
    fe_mul(&t2, &t2, &t1);
    fe_sq_n(&t3, &t2, 100);
    fe_mul(&t2, &t3, &t2);
    fe_sq_n(&t2, &t2, 50);
    fe_mul(&t1, &t2, &t1);
    fe_sq_n(&t1, &t1, 5);
    fe_mul(r, &t1, &t0);
}

__device__ int fe_isnegative(const Fe* f) {
    u8 s[32];
    fe_tobytes(s, f);
    return s[0] & 1;
}

// =============================================================================
// EXTENDED POINT ARITHMETIC
// =============================================================================

__device__ void ge_p3_0(GeP3* p) {
    fe_0(&p->X); fe_1(&p->Y); fe_1(&p->Z); fe_0(&p->T);
}

__device__ void ge_p3_dbl(GeP3* r, const GeP3* p) {
    Fe A, B, C, D, E, F, G, H;
    
    fe_sq(&A, &p->X);
    fe_sq(&B, &p->Y);
    fe_sq(&C, &p->Z);
    fe_add(&C, &C, &C);
    fe_neg(&D, &A);
    fe_add(&E, &p->X, &p->Y);
    fe_sq(&E, &E);
    fe_sub(&E, &E, &A);
    fe_sub(&E, &E, &B);
    fe_add(&G, &D, &B);
    fe_sub(&F, &G, &C);
    fe_sub(&H, &D, &B);
    fe_mul(&r->X, &E, &F);
    fe_mul(&r->Y, &G, &H);
    fe_mul(&r->T, &E, &H);
    fe_mul(&r->Z, &F, &G);
}

__device__ void ge_p3_add(GeP3* r, const GeP3* p, const GeP3* q) {
    Fe A, B, C, D, E, F, G, H;
    
    fe_sub(&A, &p->Y, &p->X);
    fe_sub(&B, &q->Y, &q->X);
    fe_mul(&A, &A, &B);
    fe_add(&B, &p->Y, &p->X);
    fe_add(&C, &q->Y, &q->X);
    fe_mul(&B, &B, &C);
    fe_mul(&C, &p->T, &q->T);
    Fe d2; d2.v[0] = D2[0]; d2.v[1] = D2[1]; d2.v[2] = D2[2]; d2.v[3] = D2[3]; d2.v[4] = D2[4];
    fe_mul(&C, &C, &d2);
    fe_mul(&D, &p->Z, &q->Z);
    fe_add(&D, &D, &D);
    fe_sub(&E, &B, &A);
    fe_sub(&F, &D, &C);
    fe_add(&G, &D, &C);
    fe_add(&H, &B, &A);
    fe_mul(&r->X, &E, &F);
    fe_mul(&r->Y, &G, &H);
    fe_mul(&r->T, &E, &H);
    fe_mul(&r->Z, &F, &G);
}

__device__ void ge_tobytes(u8* s, const GeP3* p) {
    Fe recip, x, y;
    fe_invert(&recip, &p->Z);
    fe_mul(&x, &p->X, &recip);
    fe_mul(&y, &p->Y, &recip);
    fe_tobytes(s, &y);
    s[31] ^= fe_isnegative(&x) << 7;
}

// =============================================================================
// SCALAR MULTIPLICATION WITH PRECOMPUTED TABLE
// =============================================================================

__device__ void sc_clamp(u8* s) {
    s[0] &= 248;
    s[31] &= 127;
    s[31] |= 64;
}

// Simple double-and-add scalar multiplication (low stack usage)
__device__ void ge_scalarmult_base(GeP3* r, const u8* scalar) {
    // Load base point from canonical byte representation
    GeP3 B;
    fe_frombytes(&B.X, BASE_X_BYTES);
    fe_frombytes(&B.Y, BASE_Y_BYTES);
    fe_1(&B.Z);
    fe_mul(&B.T, &B.X, &B.Y);
    
    // Initialize result to identity
    ge_p3_0(r);
    
    // Double-and-add from MSB
    GeP3 tmp;
    for (int i = 254; i >= 0; i--) {
        ge_p3_dbl(&tmp, r);
        fe_copy(&r->X, &tmp.X); fe_copy(&r->Y, &tmp.Y);
        fe_copy(&r->Z, &tmp.Z); fe_copy(&r->T, &tmp.T);
        
        int byte_idx = i >> 3;
        int bit_idx = i & 7;
        if ((scalar[byte_idx] >> bit_idx) & 1) {
            ge_p3_add(&tmp, r, &B);
            fe_copy(&r->X, &tmp.X); fe_copy(&r->Y, &tmp.Y);
            fe_copy(&r->Z, &tmp.Z); fe_copy(&r->T, &tmp.T);
        }
    }
}

// =============================================================================
// BASE58 ENCODING
// =============================================================================

__device__ int base58_encode(u8* output, const u8* input, int input_len) {
    int zeros = 0;
    while (zeros < input_len && input[zeros] == 0) zeros++;
    
    u8 buf[50];
    int buf_len = 0;
    u8 num[33];
    for (int i = 0; i < input_len; i++) num[i] = input[i];
    int num_len = input_len;
    
    while (num_len > 0) {
        int carry = 0;
        for (int i = 0; i < num_len; i++) {
            int val = carry * 256 + num[i];
            num[i] = val / 58;
            carry = val % 58;
        }
        buf[buf_len++] = (u8)carry;
        
        int start = 0;
        while (start < num_len && num[start] == 0) start++;
        if (start > 0) {
            for (int i = 0; i < num_len - start; i++) num[i] = num[start + i];
            num_len -= start;
        }
        if (num_len == 1 && num[0] == 0) num_len = 0;
    }
    
    int out_len = 0;
    for (int i = 0; i < zeros; i++) output[out_len++] = '1';
    for (int i = buf_len - 1; i >= 0; i--) output[out_len++] = BASE58_ALPHABET[buf[i]];
    
    return out_len;
}

// =============================================================================
// MAIN KERNEL - Simplified interface with config struct
// =============================================================================

// Config layout: [batch_size, num_prefixes, suffix_len, case_insensitive, prefix_total_len]
// Prefix info layout: [offset0, len0, offset1, len1, ...]
// Pattern data: [prefix bytes...][suffix bytes...]

extern "C" __global__ void ed25519_grind(
    unsigned long long* rng_states,
    unsigned char* results,           // Combined: [seed(32) + pubkey(32) + addr(50) + addr_len(1)] * batch
    int* results_match,
    const int* config,                // [batch_size, num_prefixes, suffix_len, case_insensitive]
    const int* prefix_info,           // [offset, len] pairs for each prefix
    const unsigned char* patterns     // prefix bytes followed by suffix bytes
) {
    int batch_size = config[0];
    int num_prefixes = config[1];
    int suffix_len = config[2];
    int case_insensitive = config[3];
    int prefix_total_len = config[4];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;
    
    unsigned long long s = rng_states[idx];
    
    u8 seed[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        seed[i] = (u8)(s & 0xFF);
    }
    rng_states[idx] = s;
    
    u8 hash[64];
    sha512_32(seed, hash);
    
    u8 scalar[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) scalar[i] = hash[i];
    sc_clamp(scalar);
    
    GeP3 A;
    ge_scalarmult_base(&A, scalar);
    
    u8 pubkey[32];
    ge_tobytes(pubkey, &A);
    
    u8 address[50];
    int addr_len = base58_encode(address, pubkey, 32);
    
    // Check suffix match
    int suffix_match = 1;
    const u8* suffix = patterns + prefix_total_len;
    if (suffix_len > 0 && addr_len >= suffix_len) {
        for (int i = 0; i < suffix_len; i++) {
            u8 a = address[addr_len - suffix_len + i];
            u8 b = suffix[i];
            if (case_insensitive) {
                if (a >= 'A' && a <= 'Z') a += 32;
                if (b >= 'A' && b <= 'Z') b += 32;
            }
            if (a != b) { suffix_match = 0; break; }
        }
    }
    
    // Check prefix matches
    int matched = 0;
    if (suffix_match) {
        for (int p = 0; p < num_prefixes && !matched; p++) {
            int poff = prefix_info[p * 2];
            int plen = prefix_info[p * 2 + 1];
            if (plen > 0 && addr_len >= plen) {
                int match = 1;
                for (int i = 0; i < plen && match; i++) {
                    u8 a = address[i];
                    u8 b = patterns[poff + i];
                    if (case_insensitive) {
                        if (a >= 'A' && a <= 'Z') a += 32;
                        if (b >= 'A' && b <= 'Z') b += 32;
                    }
                    if (a != b) match = 0;
                }
                if (match) matched = 1;
            }
        }
    }
    
    results_match[idx] = matched;
    
    // Store results for this thread
    int base = idx * 115;  // 32 + 32 + 50 + 1
    for (int i = 0; i < 32; i++) results[base + i] = seed[i];
    for (int i = 0; i < 32; i++) results[base + 32 + i] = pubkey[i];
    for (int i = 0; i < addr_len; i++) results[base + 64 + i] = address[i];
    results[base + 114] = (u8)addr_len;
}
"#;

pub fn is_gpu_available() -> bool {
    std::path::Path::new("/dev/nvidia0").exists() && 
    CudaDevice::new(0).is_ok()
}

pub fn get_gpu_info() -> Option<String> {
    let mut names = Vec::new();
    for i in 0..16 {
        if let Ok(dev) = CudaDevice::new(i) {
            if let Ok(name) = dev.name() { names.push(name); }
        } else { break; }
    }
    if names.is_empty() { None } else { Some(names.join("\n")) }
}

pub fn get_num_gpus() -> usize {
    (0..16).take_while(|&i| CudaDevice::new(i).is_ok()).count()
}

/// Full GPU Ed25519 grinding - all computation on GPU
pub fn grind_multi_gpu(
    tx: Sender<GrindResult>,
    running: Arc<AtomicBool>,
    config: Arc<GrindConfig>,
    total_checked: Arc<AtomicU64>,
) -> Result<(), String> {
    let num_gpus = get_num_gpus();
    if num_gpus == 0 { return Err("No GPUs".to_string()); }
    
    eprintln!("🚀 Starting FULL GPU Ed25519 on {} GPUs", num_gpus);
    eprintln!("   All Ed25519 computation runs on GPU - no CPU bottleneck!");
    
    let mut handles = vec![];
    
    for gpu_id in 0..num_gpus {
        let tx = tx.clone();
        let running = running.clone();
        let config = config.clone();
        let total_checked = total_checked.clone();
        
        handles.push(std::thread::spawn(move || {
            if let Err(e) = gpu_ed25519_worker(gpu_id, tx, running, config, total_checked) {
                eprintln!("GPU {} error: {}", gpu_id, e);
            }
        }));
    }
    
    for h in handles { let _ = h.join(); }
    Ok(())
}

fn gpu_ed25519_worker(
    gpu_id: usize,
    tx: Sender<GrindResult>,
    running: Arc<AtomicBool>,
    config: Arc<GrindConfig>,
    total_checked: Arc<AtomicU64>,
) -> Result<(), String> {
    let dev = CudaDevice::new(gpu_id).map_err(|e| e.to_string())?;
    eprintln!("GPU {}: {}", gpu_id, dev.name().unwrap_or_default());
    
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(CUDA_ED25519_KERNEL, cudarc::nvrtc::CompileOptions {
        arch: Some("sm_80"),
        options: vec!["--device-int128".to_string()],
        ..Default::default()
    }).map_err(|e| format!("NVRTC compile error: {}", e))?;
    
    dev.load_ptx(ptx, "ed25519", &["ed25519_grind"]).map_err(|e| e.to_string())?;
    let func = dev.get_func("ed25519", "ed25519_grind").ok_or("Failed to get kernel")?;
    
    let batch_size: usize = 512 * 1024;
    let threads_per_block = 256u32;
    let num_blocks = (batch_size as u32 + threads_per_block - 1) / threads_per_block;
    
    // Initialize RNG states
    let mut rng = SmallRng::from_entropy();
    let states: Vec<u64> = (0..batch_size).map(|_| rng.next_u64()).collect();
    let mut states_gpu = dev.htod_copy(states).map_err(|e| e.to_string())?;
    
    // Combined results buffer: [seed(32) + pubkey(32) + addr(50) + addr_len(1)] * batch = 115 bytes each
    let mut results_gpu: CudaSlice<u8> = dev.alloc_zeros(batch_size * 115).map_err(|e| e.to_string())?;
    let mut results_match: CudaSlice<i32> = dev.alloc_zeros(batch_size).map_err(|e| e.to_string())?;
    
    // Prepare prefix data
    let mut prefix_data: Vec<u8> = Vec::new();
    let mut prefix_info: Vec<i32> = Vec::new();
    
    for prefix in &config.prefixes {
        prefix_info.push(prefix_data.len() as i32);  // offset
        prefix_info.push(prefix.len() as i32);       // length
        prefix_data.extend(prefix.as_bytes());
    }
    
    let prefix_total_len = prefix_data.len();
    
    // Add suffix to patterns
    let suffix_bytes = config.suffix.as_bytes();
    prefix_data.extend(suffix_bytes);
    
    // Pad if empty
    if prefix_data.is_empty() { prefix_data.push(0); }
    if prefix_info.is_empty() { prefix_info.push(0); prefix_info.push(0); }
    
    // Config: [batch_size, num_prefixes, suffix_len, case_insensitive, prefix_total_len]
    let config_data: Vec<i32> = vec![
        batch_size as i32,
        config.prefixes.len() as i32,
        suffix_bytes.len() as i32,
        if config.case_insensitive { 1 } else { 0 },
        prefix_total_len as i32,
    ];
    
    let config_gpu = dev.htod_copy(config_data).map_err(|e| e.to_string())?;
    let prefix_info_gpu = dev.htod_copy(prefix_info).map_err(|e| e.to_string())?;
    let patterns_gpu = dev.htod_copy(prefix_data).map_err(|e| e.to_string())?;
    
    // Host buffers
    let mut host_results = vec![0u8; batch_size * 115];
    let mut host_match = vec![0i32; batch_size];
    
    let cfg = LaunchConfig {
        block_dim: (threads_per_block, 1, 1),
        grid_dim: (num_blocks, 1, 1),
        shared_mem_bytes: 0,
    };
    
    while running.load(Ordering::Relaxed) {
        unsafe {
            func.clone().launch(cfg, (
                &mut states_gpu,
                &mut results_gpu,
                &mut results_match,
                &config_gpu,
                &prefix_info_gpu,
                &patterns_gpu,
            ))
        }.map_err(|e| e.to_string())?;
        
        dev.dtoh_sync_copy_into(&results_match, &mut host_match).map_err(|e| e.to_string())?;
        
        let matches: Vec<usize> = host_match.iter().enumerate()
            .filter(|(_, &m)| m != 0)
            .map(|(i, _)| i)
            .collect();
        
        if !matches.is_empty() {
            dev.dtoh_sync_copy_into(&results_gpu, &mut host_results).map_err(|e| e.to_string())?;
            
            for &i in &matches {
                let base = i * 115;
                let seed: [u8; 32] = host_results[base..base+32].try_into().unwrap();
                let pubkey: [u8; 32] = host_results[base+32..base+64].try_into().unwrap();
                let addr_len = host_results[base + 114] as usize;
                let address = String::from_utf8_lossy(&host_results[base+64..base+64+addr_len]).to_string();
                
                let matched_prefix = config.prefixes.iter().find(|p| {
                    if config.case_insensitive {
                        address.to_lowercase().starts_with(&p.to_lowercase())
                    } else {
                        address.starts_with(p.as_str())
                    }
                }).cloned();
                
                let mut keypair = [0u8; 64];
                keypair[..32].copy_from_slice(&seed);
                keypair[32..].copy_from_slice(&pubkey);
                
                let _ = tx.send(GrindResult {
                    keypair_bytes: keypair,
                    address,
                    matched_prefix,
                });
            }
        }
        
        total_checked.fetch_add(batch_size as u64, Ordering::Relaxed);
    }
    
    Ok(())
}
