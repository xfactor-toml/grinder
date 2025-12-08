// Test GPU Ed25519 implementation against CPU
use cudarc::driver::{CudaDevice, CudaSlice, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::compile_ptx_with_opts;
use ed25519_dalek::SigningKey;
use sha2::{Sha512, Digest};
use rand::rngs::SmallRng;
use rand::{RngCore, SeedableRng};

const TEST_KERNEL: &str = r#"
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

struct Fe { u64 v[5]; };
struct GeP3 { Fe X, Y, Z, T; };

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

__device__ __constant__ u64 SHA512_K[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80dede5d8f0c28e0ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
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

__device__ __constant__ char BASE58_ALPHABET[58] = {
    '1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z',
    'a','b','c','d','e','f','g','h','i','j','k','m','n','o','p','q','r','s','t','u','v','w','x','y','z'
};

__device__ __forceinline__ u64 rotr64(u64 x, int n) { return (x >> n) | (x << (64 - n)); }
__device__ __forceinline__ u64 Ch(u64 x, u64 y, u64 z) { return (x & y) ^ (~x & z); }
__device__ __forceinline__ u64 Maj(u64 x, u64 y, u64 z) { return (x & y) ^ (x & z) ^ (y & z); }
__device__ __forceinline__ u64 Sigma0(u64 x) { return rotr64(x, 28) ^ rotr64(x, 34) ^ rotr64(x, 39); }
__device__ __forceinline__ u64 Sigma1(u64 x) { return rotr64(x, 14) ^ rotr64(x, 18) ^ rotr64(x, 41); }
__device__ __forceinline__ u64 sigma0(u64 x) { return rotr64(x, 1) ^ rotr64(x, 8) ^ (x >> 7); }
__device__ __forceinline__ u64 sigma1(u64 x) { return rotr64(x, 19) ^ rotr64(x, 61) ^ (x >> 6); }

__device__ void sha512_32(const u8* input, u8* output) {
    // Use local const array for K constants - most reliable
    const u64 K[80] = {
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
    
    u64 H[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    u64 W[80];
    for (int i = 0; i < 4; i++) {
        W[i] = ((u64)input[i*8] << 56) | ((u64)input[i*8+1] << 48) |
               ((u64)input[i*8+2] << 40) | ((u64)input[i*8+3] << 32) |
               ((u64)input[i*8+4] << 24) | ((u64)input[i*8+5] << 16) |
               ((u64)input[i*8+6] << 8) | (u64)input[i*8+7];
    }
    W[4] = 0x8000000000000000ULL;
    for (int i = 5; i < 15; i++) W[i] = 0;
    W[15] = 256;
    for (int i = 16; i < 80; i++) W[i] = sigma1(W[i-2]) + W[i-7] + sigma0(W[i-15]) + W[i-16];
    u64 a = H[0], b = H[1], c = H[2], d = H[3];
    u64 e = H[4], f = H[5], g = H[6], h = H[7];
    for (int i = 0; i < 80; i++) {
        u64 T1 = h + Sigma1(e) + Ch(e, f, g) + K[i] + W[i];
        u64 T2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + T1;
        d = c; c = b; b = a; a = T1 + T2;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d;
    H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    for (int i = 0; i < 8; i++) {
        output[i*8] = (u8)(H[i] >> 56); output[i*8+1] = (u8)(H[i] >> 48);
        output[i*8+2] = (u8)(H[i] >> 40); output[i*8+3] = (u8)(H[i] >> 32);
        output[i*8+4] = (u8)(H[i] >> 24); output[i*8+5] = (u8)(H[i] >> 16);
        output[i*8+6] = (u8)(H[i] >> 8); output[i*8+7] = (u8)H[i];
    }
}

__device__ void fe_copy(Fe* r, const Fe* a) { for (int i = 0; i < 5; i++) r->v[i] = a->v[i]; }
__device__ void fe_0(Fe* r) { for (int i = 0; i < 5; i++) r->v[i] = 0; }
__device__ void fe_1(Fe* r) { r->v[0] = 1; r->v[1] = r->v[2] = r->v[3] = r->v[4] = 0; }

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

__device__ void fe_add(Fe* r, const Fe* a, const Fe* b) {
    for (int i = 0; i < 5; i++) r->v[i] = a->v[i] + b->v[i];
}

__device__ void fe_sub(Fe* r, const Fe* a, const Fe* b) {
    r->v[0] = a->v[0] + 0xFFFFFFFFFFFDA - b->v[0];
    r->v[1] = a->v[1] + 0xFFFFFFFFFFFFE - b->v[1];
    r->v[2] = a->v[2] + 0xFFFFFFFFFFFFE - b->v[2];
    r->v[3] = a->v[3] + 0xFFFFFFFFFFFFE - b->v[3];
    r->v[4] = a->v[4] + 0xFFFFFFFFFFFFE - b->v[4];
}

__device__ void fe_neg(Fe* r, const Fe* a) {
    r->v[0] = 0xFFFFFFFFFFFDA - a->v[0];
    r->v[1] = 0xFFFFFFFFFFFFE - a->v[1];
    r->v[2] = 0xFFFFFFFFFFFFE - a->v[2];
    r->v[3] = 0xFFFFFFFFFFFFE - a->v[3];
    r->v[4] = 0xFFFFFFFFFFFFE - a->v[4];
}

// Reduce after operations to keep values bounded
__device__ void fe_reduce(Fe* r) {
    u64 c;
    c = r->v[0] >> 51; r->v[0] &= 0x7FFFFFFFFFFFF; r->v[1] += c;
    c = r->v[1] >> 51; r->v[1] &= 0x7FFFFFFFFFFFF; r->v[2] += c;
    c = r->v[2] >> 51; r->v[2] &= 0x7FFFFFFFFFFFF; r->v[3] += c;
    c = r->v[3] >> 51; r->v[3] &= 0x7FFFFFFFFFFFF; r->v[4] += c;
    c = r->v[4] >> 51; r->v[4] &= 0x7FFFFFFFFFFFF; r->v[0] += c * 19;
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
    u64 a0_2 = 2 * a0, a1_2 = 2 * a1;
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

__device__ void fe_tobytes(u8* s, const Fe* h) {
    u64 h0 = h->v[0], h1 = h->v[1], h2 = h->v[2], h3 = h->v[3], h4 = h->v[4];
    u64 q;
    // Reduce
    q = (h0 + 19) >> 51;
    q = (h1 + q) >> 51;
    q = (h2 + q) >> 51;
    q = (h3 + q) >> 51;
    q = (h4 + q) >> 51;
    h0 += 19 * q;
    
    u64 c = h0 >> 51; h0 &= 0x7FFFFFFFFFFFF;
    h1 += c; c = h1 >> 51; h1 &= 0x7FFFFFFFFFFFF;
    h2 += c; c = h2 >> 51; h2 &= 0x7FFFFFFFFFFFF;
    h3 += c; c = h3 >> 51; h3 &= 0x7FFFFFFFFFFFF;
    h4 += c; h4 &= 0x7FFFFFFFFFFFF;
    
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

__device__ int fe_isnegative(const Fe* f) {
    u8 s[32];
    fe_tobytes(s, f);
    return s[0] & 1;
}

__device__ void ge_p3_0(GeP3* p) { fe_0(&p->X); fe_1(&p->Y); fe_1(&p->Z); fe_0(&p->T); }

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

__device__ void sc_clamp(u8* s) {
    s[0] &= 248;
    s[31] &= 127;
    s[31] |= 64;
}

__device__ void ge_scalarmult_base(GeP3* r, const u8* scalar) {
    // Load base point from canonical byte representation
    GeP3 B;
    fe_frombytes(&B.X, BASE_X_BYTES);
    fe_frombytes(&B.Y, BASE_Y_BYTES);
    fe_1(&B.Z);
    fe_mul(&B.T, &B.X, &B.Y);
    ge_p3_0(r);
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

// Test: Just output the base point coordinates
extern "C" __global__ void test_basepoint(
    unsigned char* x_out,
    unsigned char* y_out
) {
    // Load base point from canonical byte representation and convert back
    Fe X, Y;
    fe_frombytes(&X, BASE_X_BYTES);
    fe_frombytes(&Y, BASE_Y_BYTES);
    
    fe_tobytes(x_out, &X);
    fe_tobytes(y_out, &Y);
}

// Simple test: just copy input to verify data transfer
extern "C" __global__ void test_copy_seed(
    const unsigned char* seed_in,
    unsigned char* seed_out
) {
    for (int i = 0; i < 32; i++) seed_out[i] = seed_in[i];
}

// Debug: output final H state after all 80 rounds
extern "C" __global__ void test_sha512_full(
    const unsigned char* seed_in,
    unsigned long long* state_out
) {
    const u64 K[80] = {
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
    
    u8 input[32];
    for (int i = 0; i < 32; i++) input[i] = seed_in[i];
    
    u64 H[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    
    u64 W[80];
    for (int i = 0; i < 4; i++) {
        W[i] = ((u64)input[i*8] << 56) | ((u64)input[i*8+1] << 48) |
               ((u64)input[i*8+2] << 40) | ((u64)input[i*8+3] << 32) |
               ((u64)input[i*8+4] << 24) | ((u64)input[i*8+5] << 16) |
               ((u64)input[i*8+6] << 8) | (u64)input[i*8+7];
    }
    W[4] = 0x8000000000000000ULL;
    for (int i = 5; i < 15; i++) W[i] = 0;
    W[15] = 256;
    for (int i = 16; i < 80; i++) W[i] = sigma1(W[i-2]) + W[i-7] + sigma0(W[i-15]) + W[i-16];
    
    u64 a = H[0], b = H[1], c = H[2], d = H[3];
    u64 e = H[4], f = H[5], g = H[6], h = H[7];
    
    // All 80 rounds
    for (int i = 0; i < 80; i++) {
        u64 T1 = h + Sigma1(e) + Ch(e, f, g) + K[i] + W[i];
        u64 T2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + T1;
        d = c; c = b; b = a; a = T1 + T2;
    }
    
    state_out[0] = a;
    state_out[1] = e;
}

extern "C" __global__ void test_ed25519(
    const unsigned char* seed_in,
    unsigned char* hash_out,
    unsigned char* scalar_out,
    unsigned char* pubkey_out
) {
    u8 seed[32];
    for (int i = 0; i < 32; i++) seed[i] = seed_in[i];
    
    u8 hash[64];
    sha512_32(seed, hash);
    for (int i = 0; i < 64; i++) hash_out[i] = hash[i];
    
    u8 scalar[32];
    for (int i = 0; i < 32; i++) scalar[i] = hash[i];
    sc_clamp(scalar);
    for (int i = 0; i < 32; i++) scalar_out[i] = scalar[i];
    
    GeP3 A;
    ge_scalarmult_base(&A, scalar);
    
    u8 pubkey[32];
    ge_tobytes(pubkey, &A);
    for (int i = 0; i < 32; i++) pubkey_out[i] = pubkey[i];
}
"#;

pub fn test_gpu_ed25519() -> Result<(), String> {
    println!("Testing GPU Ed25519 implementation...\n");
    
    let dev = CudaDevice::new(0).map_err(|e| e.to_string())?;
    
    let ptx = compile_ptx_with_opts(TEST_KERNEL, cudarc::nvrtc::CompileOptions {
        arch: Some("sm_80"),
        options: vec!["--device-int128".to_string()],
        ..Default::default()
    }).map_err(|e| format!("Compile error: {}", e))?;
    
    dev.load_ptx(ptx, "test", &["test_basepoint", "test_copy_seed", "test_sha512_full", "test_ed25519"]).map_err(|e| e.to_string())?;
    
    // First, test the base point
    println!("=== Testing Base Point ===");
    let bp_func = dev.get_func("test", "test_basepoint").ok_or("No basepoint function")?;
    let mut x_out = dev.alloc_zeros::<u8>(32).map_err(|e| e.to_string())?;
    let mut y_out = dev.alloc_zeros::<u8>(32).map_err(|e| e.to_string())?;
    
    let cfg = LaunchConfig { block_dim: (1, 1, 1), grid_dim: (1, 1, 1), shared_mem_bytes: 0 };
    unsafe { bp_func.launch(cfg, (&mut x_out, &mut y_out)) }.map_err(|e| e.to_string())?;
    
    let mut gpu_x = vec![0u8; 32];
    let mut gpu_y = vec![0u8; 32];
    dev.dtoh_sync_copy_into(&x_out, &mut gpu_x).map_err(|e| e.to_string())?;
    dev.dtoh_sync_copy_into(&y_out, &mut gpu_y).map_err(|e| e.to_string())?;
    
    // Expected base point coordinates (little-endian)
    let expected_x: [u8; 32] = [
        0x1a, 0xd5, 0x25, 0x8f, 0x60, 0x2d, 0x56, 0xc9,
        0xb2, 0xa7, 0x25, 0x95, 0x60, 0xc7, 0x2c, 0x69,
        0x5c, 0xdc, 0xd6, 0xfd, 0x31, 0xe2, 0xa4, 0xc0,
        0xfe, 0x53, 0x6e, 0xcd, 0xd3, 0x36, 0x69, 0x21,
    ];
    let expected_y: [u8; 32] = [
        0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    ];
    
    println!("GPU X:      {:02x?}", &gpu_x[..8]);
    println!("Expected X: {:02x?}", &expected_x[..8]);
    println!("X match: {}", if gpu_x == expected_x { "✅" } else { "❌" });
    
    println!("GPU Y:      {:02x?}", &gpu_y[..8]);
    println!("Expected Y: {:02x?}", &expected_y[..8]);
    println!("Y match: {}", if gpu_y == expected_y { "✅" } else { "❌" });
    
    // Test data transfer first
    println!("\n=== Testing Data Transfer ===");
    let seed: [u8; 32] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    ];
    
    let copy_func = dev.get_func("test", "test_copy_seed").ok_or("No copy function")?;
    let seed_in = dev.htod_copy(seed.to_vec()).map_err(|e| e.to_string())?;
    let mut seed_out: CudaSlice<u8> = dev.alloc_zeros(32).map_err(|e| e.to_string())?;
    unsafe { copy_func.launch(cfg, (&seed_in, &mut seed_out)) }.map_err(|e| e.to_string())?;
    let mut gpu_seed_copy = vec![0u8; 32];
    dev.dtoh_sync_copy_into(&seed_out, &mut gpu_seed_copy).map_err(|e| e.to_string())?;
    let seed_transfer_ok = gpu_seed_copy == seed.to_vec();
    println!("Input seed:  {:02x?}...", &seed[..8]);
    println!("GPU copy:    {:02x?}...", &gpu_seed_copy[..8]);
    println!("Transfer OK: {}", if seed_transfer_ok { "✅" } else { "❌" });
    
    // Test SHA-512 Full (all 80 rounds)
    println!("\n=== Testing SHA-512 Full ===");
    let full_func = dev.get_func("test", "test_sha512_full").ok_or("No full function")?;
    let seed_full = dev.htod_copy(seed.to_vec()).map_err(|e| e.to_string())?;
    let mut state_out: CudaSlice<u64> = dev.alloc_zeros(2).map_err(|e| e.to_string())?;
    unsafe { full_func.clone().launch(cfg, (&seed_full, &mut state_out)) }.map_err(|e| e.to_string())?;
    let mut state_values = vec![0u64; 2];
    dev.dtoh_sync_copy_into(&state_out, &mut state_values).map_err(|e| e.to_string())?;
    // Expected after 40 rounds: a = bacb341158dc03f7, e = 3f038680c854a742
    println!("GPU a = {:016x} (expect bacb341158dc03f7)", state_values[0]);
    println!("GPU e = {:016x} (expect 3f038680c854a742)", state_values[1]);
    
    // Test SHA-512
    println!("\n=== Testing SHA-512 ===");
    
    // CPU SHA-512
    let mut hasher = Sha512::new();
    hasher.update(&seed);
    let cpu_hash: Vec<u8> = hasher.finalize().to_vec();
    println!("CPU SHA-512: {:02x?}...", &cpu_hash[..8]);
    
    // Now full Ed25519 test
    println!("\n=== Testing Full Ed25519 ===");
    let func = dev.get_func("test", "test_ed25519").ok_or("No function")?;
    
    let signing_key = SigningKey::from_bytes(&seed);
    let cpu_pubkey = signing_key.verifying_key();
    let cpu_address = bs58::encode(cpu_pubkey.as_bytes()).into_string();
    
    println!("CPU Pubkey:  {:02x?}...", &cpu_pubkey.as_bytes()[..8]);
    println!("CPU Address: {}", cpu_address);
    
    let seed_gpu = dev.htod_copy(seed.to_vec()).map_err(|e| e.to_string())?;
    let mut hash_gpu = dev.alloc_zeros::<u8>(64).map_err(|e| e.to_string())?;
    let mut scalar_gpu = dev.alloc_zeros::<u8>(32).map_err(|e| e.to_string())?;
    let mut pubkey_gpu = dev.alloc_zeros::<u8>(32).map_err(|e| e.to_string())?;
    
    unsafe {
        func.launch(cfg, (
            &seed_gpu,
            &mut hash_gpu,
            &mut scalar_gpu,
            &mut pubkey_gpu,
        ))
    }.map_err(|e| e.to_string())?;
    
    let mut gpu_hash = vec![0u8; 64];
    let mut gpu_scalar = vec![0u8; 32];
    let mut gpu_pubkey = vec![0u8; 32];
    
    dev.dtoh_sync_copy_into(&hash_gpu, &mut gpu_hash).map_err(|e| e.to_string())?;
    dev.dtoh_sync_copy_into(&scalar_gpu, &mut gpu_scalar).map_err(|e| e.to_string())?;
    dev.dtoh_sync_copy_into(&pubkey_gpu, &mut gpu_pubkey).map_err(|e| e.to_string())?;
    
    let gpu_address = bs58::encode(&gpu_pubkey).into_string();
    
    println!("\nGPU Hash:    {:02x?}...", &gpu_hash[..8]);
    println!("GPU Scalar:  {:02x?}...", &gpu_scalar[..8]);
    println!("GPU Pubkey:  {:02x?}...", &gpu_pubkey[..8]);
    println!("GPU Address: {}", gpu_address);
    
    let hash_match = gpu_hash == cpu_hash;
    let pubkey_match = gpu_pubkey == cpu_pubkey.as_bytes();
    
    println!("\n=== Results ===");
    println!("SHA-512 match: {}", if hash_match { "✅" } else { "❌" });
    println!("Pubkey match:  {}", if pubkey_match { "✅" } else { "❌" });
    
    if !pubkey_match {
        // Print the expected scalar (SHA-512 lower 32 bytes with clamping)
        let mut expected_scalar = cpu_hash[..32].to_vec();
        expected_scalar[0] &= 248;
        expected_scalar[31] &= 127;
        expected_scalar[31] |= 64;
        println!("\nExpected scalar: {:02x?}...", &expected_scalar[..8]);
        println!("GPU scalar:      {:02x?}...", &gpu_scalar[..8]);
        println!("Scalar match: {}", if gpu_scalar == expected_scalar { "✅" } else { "❌" });
    }
    
    Ok(())
}

/// Comprehensive verification test: GPU implementation vs CPU implementation
/// Tests multiple random seeds to ensure GPU produces identical results to CPU
pub fn verify_gpu_against_cpu(num_tests: usize) -> Result<(), String> {
    println!("\n{}", "=".repeat(70));
    println!("  GPU vs CPU Verification Test ({} random seeds)", num_tests);
    println!("{}\n", "=".repeat(70));
    
    let dev = CudaDevice::new(0).map_err(|e| format!("Failed to create CUDA device: {}", e))?;
    println!("✓ CUDA device: {}", dev.name().unwrap_or_else(|_| "Unknown".to_string()));
    
    // Compile the test kernel
    let ptx = compile_ptx_with_opts(TEST_KERNEL, cudarc::nvrtc::CompileOptions {
        arch: Some("sm_80"),
        options: vec!["--device-int128".to_string()],
        ..Default::default()
    }).map_err(|e| format!("Compile error: {}", e))?;
    
    dev.load_ptx(ptx, "test", &["test_basepoint", "test_copy_seed", "test_sha512_full", "test_ed25519"]).map_err(|e| e.to_string())?;
    println!("✓ Kernel compiled and loaded\n");
    
    let func = dev.get_func("test", "test_ed25519").ok_or("Failed to get test_ed25519 function")?;
    let cfg = LaunchConfig { block_dim: (1, 1, 1), grid_dim: (1, 1, 1), shared_mem_bytes: 0 };
    
    // Allocate GPU buffers once
    let mut hash_gpu: CudaSlice<u8> = dev.alloc_zeros(64).map_err(|e| e.to_string())?;
    let mut scalar_gpu: CudaSlice<u8> = dev.alloc_zeros(32).map_err(|e| e.to_string())?;
    let mut pubkey_gpu: CudaSlice<u8> = dev.alloc_zeros(32).map_err(|e| e.to_string())?;
    
    let mut rng = SmallRng::from_entropy();
    let mut passed = 0;
    let mut failed = 0;
    let mut failures: Vec<(usize, [u8; 32], String)> = Vec::new();
    
    println!("Running tests...\n");
    
    for i in 0..num_tests {
        // Generate random seed
        let mut seed = [0u8; 32];
        rng.fill_bytes(&mut seed);
        
        // CPU implementation (known correct - ed25519-dalek)
        let signing_key = SigningKey::from_bytes(&seed);
        let cpu_pubkey = signing_key.verifying_key();
        let cpu_pubkey_bytes = cpu_pubkey.as_bytes();
        let cpu_address = bs58::encode(cpu_pubkey_bytes).into_string();
        
        // GPU implementation
        let seed_gpu = dev.htod_copy(seed.to_vec()).map_err(|e| e.to_string())?;
        
        unsafe {
            func.clone().launch(cfg, (
                &seed_gpu,
                &mut hash_gpu,
                &mut scalar_gpu,
                &mut pubkey_gpu,
            ))
        }.map_err(|e| e.to_string())?;
        
        let mut gpu_pubkey = vec![0u8; 32];
        dev.dtoh_sync_copy_into(&pubkey_gpu, &mut gpu_pubkey).map_err(|e| e.to_string())?;
        let gpu_address = bs58::encode(&gpu_pubkey).into_string();
        
        // Compare results
        let pubkey_matches = gpu_pubkey == cpu_pubkey_bytes;
        let address_matches = gpu_address == cpu_address;
        
        if pubkey_matches && address_matches {
            passed += 1;
            // Print progress every 100 tests or at key milestones
            if (i + 1) % 100 == 0 || i + 1 == num_tests {
                print!("\r  Progress: {}/{} tests ({} passed, {} failed)", 
                    i + 1, num_tests, passed, failed);
                std::io::Write::flush(&mut std::io::stdout()).ok();
            }
        } else {
            failed += 1;
            let error_msg = if !pubkey_matches {
                format!("Pubkey mismatch: CPU={:02x?}... GPU={:02x?}...", 
                    &cpu_pubkey_bytes[..8], &gpu_pubkey[..8])
            } else {
                format!("Address mismatch: CPU={} GPU={}", cpu_address, gpu_address)
            };
            failures.push((i, seed, error_msg));
            
            // Print failure immediately
            println!("\n  ❌ Test {} FAILED", i);
            println!("     Seed: {:02x?}...", &seed[..8]);
        }
    }
    
    println!("\n");
    
    // Summary
    println!("{}", "=".repeat(70));
    println!("  VERIFICATION RESULTS");
    println!("{}", "=".repeat(70));
    println!("  Total tests:  {}", num_tests);
    println!("  Passed:       {} ✅", passed);
    println!("  Failed:       {} {}", failed, if failed > 0 { "❌" } else { "" });
    println!("  Success rate: {:.2}%", (passed as f64 / num_tests as f64) * 100.0);
    
    if !failures.is_empty() {
        println!("\n  First 5 failures:");
        for (i, (test_num, seed, error)) in failures.iter().take(5).enumerate() {
            println!("    {}. Test #{}: {}", i + 1, test_num, error);
            println!("       Seed: {:02x?}", seed);
        }
    }
    
    println!("{}\n", "=".repeat(70));
    
    if failed > 0 {
        Err(format!("{} tests failed out of {}", failed, num_tests))
    } else {
        println!("✓ All {} tests passed! GPU implementation matches CPU.\n", num_tests);
        Ok(())
    }
}

/// Batch verification test: Tests GPU with batch processing (similar to production)
/// This tests the production kernel path more closely
pub fn verify_gpu_batch_against_cpu(batch_size: usize, num_seeds: usize) -> Result<(), String> {
    use super::gpu::CUDA_ED25519_KERNEL;
    
    println!("\n{}", "=".repeat(70));
    println!("  GPU Batch vs CPU Verification Test");
    println!("  Batch size: {}, Seeds to verify: {}", batch_size, num_seeds);
    println!("{}\n", "=".repeat(70));
    
    let dev = CudaDevice::new(0).map_err(|e| format!("Failed to create CUDA device: {}", e))?;
    println!("✓ CUDA device: {}", dev.name().unwrap_or_else(|_| "Unknown".to_string()));
    
    // Compile the production kernel
    let ptx = compile_ptx_with_opts(CUDA_ED25519_KERNEL, cudarc::nvrtc::CompileOptions {
        arch: Some("sm_80"),
        options: vec!["--device-int128".to_string()],
        ..Default::default()
    }).map_err(|e| format!("Compile error: {}", e))?;
    
    dev.load_ptx(ptx, "ed25519", &["ed25519_grind"]).map_err(|e| e.to_string())?;
    let func = dev.get_func("ed25519", "ed25519_grind").ok_or("Failed to get kernel")?;
    println!("✓ Production kernel compiled and loaded\n");
    
    let threads_per_block = 256u32;
    let num_blocks = (batch_size as u32 + threads_per_block - 1) / threads_per_block;
    
    // Initialize RNG states from known seeds so we can reproduce on CPU
    let mut rng = SmallRng::seed_from_u64(12345); // Fixed seed for reproducibility
    let initial_states: Vec<u64> = (0..batch_size).map(|_| rng.next_u64()).collect();
    let mut states_gpu = dev.htod_copy(initial_states.clone()).map_err(|e| e.to_string())?;
    
    // Results buffer: [seed(32) + pubkey(32) + addr(50) + addr_len(1)] * batch = 115 bytes each
    let mut results_gpu: CudaSlice<u8> = dev.alloc_zeros(batch_size * 115).map_err(|e| e.to_string())?;
    let mut results_match: CudaSlice<i32> = dev.alloc_zeros(batch_size).map_err(|e| e.to_string())?;
    
    // Config: [batch_size, num_prefixes, suffix_len, case_insensitive, prefix_total_len]
    // Empty patterns - we're just testing key generation, not matching
    let config = vec![batch_size as i32, 0, 0, 0, 0];
    let config_gpu = dev.htod_copy(config).map_err(|e| e.to_string())?;
    let prefix_info: Vec<i32> = vec![];
    let prefix_info_gpu = dev.htod_copy(prefix_info).map_err(|e| e.to_string())?;
    let patterns: Vec<u8> = vec![0]; // Dummy pattern
    let patterns_gpu = dev.htod_copy(patterns).map_err(|e| e.to_string())?;
    
    println!("Running GPU batch...");
    
    // Launch kernel
    let launch_cfg = LaunchConfig {
        block_dim: (threads_per_block, 1, 1),
        grid_dim: (num_blocks, 1, 1),
        shared_mem_bytes: 0,
    };
    
    unsafe {
        func.launch(launch_cfg, (
            &mut states_gpu,
            &mut results_gpu,
            &mut results_match,
            &config_gpu,
            &prefix_info_gpu,
            &patterns_gpu,
        ))
    }.map_err(|e| e.to_string())?;
    
    // Copy results back
    let mut results = vec![0u8; batch_size * 115];
    dev.dtoh_sync_copy_into(&results_gpu, &mut results).map_err(|e| e.to_string())?;
    
    println!("Verifying {} seeds against CPU...\n", num_seeds.min(batch_size));
    
    let mut passed = 0;
    let mut failed = 0;
    let verify_count = num_seeds.min(batch_size);
    
    for i in 0..verify_count {
        let base = i * 115;
        let gpu_seed: [u8; 32] = results[base..base+32].try_into().unwrap();
        let gpu_pubkey: [u8; 32] = results[base+32..base+64].try_into().unwrap();
        let addr_len = results[base + 114] as usize;
        let gpu_address = String::from_utf8_lossy(&results[base+64..base+64+addr_len]).to_string();
        
        // CPU implementation with the same seed
        let signing_key = SigningKey::from_bytes(&gpu_seed);
        let cpu_pubkey = signing_key.verifying_key();
        let cpu_pubkey_bytes = cpu_pubkey.as_bytes();
        let cpu_address = bs58::encode(cpu_pubkey_bytes).into_string();
        
        let pubkey_matches = &gpu_pubkey[..] == cpu_pubkey_bytes;
        let address_matches = gpu_address == cpu_address;
        
        if pubkey_matches && address_matches {
            passed += 1;
        } else {
            failed += 1;
            if failed <= 5 {
                println!("  ❌ Test {} FAILED", i);
                println!("     Seed: {:02x?}...", &gpu_seed[..8]);
                println!("     CPU pubkey:  {:02x?}...", &cpu_pubkey_bytes[..8]);
                println!("     GPU pubkey:  {:02x?}...", &gpu_pubkey[..8]);
                println!("     CPU address: {}", cpu_address);
                println!("     GPU address: {}", gpu_address);
            }
        }
        
        if (i + 1) % 100 == 0 || i + 1 == verify_count {
            print!("\r  Progress: {}/{} ({} passed, {} failed)", 
                i + 1, verify_count, passed, failed);
            std::io::Write::flush(&mut std::io::stdout()).ok();
        }
    }
    
    println!("\n");
    
    // Summary
    println!("{}", "=".repeat(70));
    println!("  BATCH VERIFICATION RESULTS");
    println!("{}", "=".repeat(70));
    println!("  Total verified: {}", verify_count);
    println!("  Passed:         {} ✅", passed);
    println!("  Failed:         {} {}", failed, if failed > 0 { "❌" } else { "" });
    println!("  Success rate:   {:.2}%", (passed as f64 / verify_count as f64) * 100.0);
    println!("{}\n", "=".repeat(70));
    
    if failed > 0 {
        Err(format!("{} tests failed out of {}", failed, verify_count))
    } else {
        println!("✓ All {} tests passed! GPU batch implementation matches CPU.\n", verify_count);
        Ok(())
    }
}

/// Run all GPU verification tests
pub fn run_all_verification_tests() -> Result<(), String> {
    println!("\n{}", "╔".to_string() + &"═".repeat(68) + "╗");
    println!("║{:^68}║", " GPU vs CPU COMPREHENSIVE VERIFICATION ");
    println!("{}", "╚".to_string() + &"═".repeat(68) + "╝");
    
    // Test 1: Basic GPU Ed25519 test
    println!("\n[1/3] Running basic GPU Ed25519 test...");
    test_gpu_ed25519()?;
    
    // Test 2: Random seed verification (1000 seeds)
    println!("\n[2/3] Running random seed verification (1000 seeds)...");
    verify_gpu_against_cpu(1000)?;
    
    // Test 3: Batch verification (similar to production)
    println!("\n[3/3] Running batch verification test...");
    verify_gpu_batch_against_cpu(1024, 500)?;
    
    println!("\n{}", "╔".to_string() + &"═".repeat(68) + "╗");
    println!("║{:^68}║", " ALL VERIFICATION TESTS PASSED! ✓ ");
    println!("{}", "╚".to_string() + &"═".repeat(68) + "╝\n");
    
    Ok(())
}
