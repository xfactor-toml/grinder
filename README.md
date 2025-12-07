# Solana Vanity Address Grinder

A high-performance CLI tool for grinding Solana vanity addresses with optional GPU acceleration.

## Features

- 🚀 **Multi-threaded CPU grinding** - Uses all available CPU cores
- 🎮 **Optional GPU acceleration** - OpenCL support for massively parallel grinding
- 🔄 **Hybrid mode** - Use both GPU and CPU simultaneously for maximum throughput
- 🎯 **Suffix matching** - Find addresses ending with your desired pattern
- 📊 **Real-time statistics** - See your grinding rate and progress
- 💾 **Export results** - Save found keypairs to JSON file

## Installation

### Prerequisites

- Rust 1.70+ (install from https://rustup.rs)
- For GPU support: OpenCL runtime and development files

#### Installing OpenCL (for GPU support)

**Ubuntu/Debian:**
```bash
# For NVIDIA GPUs
sudo apt install nvidia-opencl-dev

# For AMD GPUs
sudo apt install mesa-opencl-icd opencl-headers

# For Intel GPUs
sudo apt install intel-opencl-icd opencl-headers
```

**macOS:**
OpenCL is included by default.

**Windows:**
Install your GPU driver - OpenCL support is usually included.

### Building

**CPU-only version:**
```bash
cargo build --release
```

**With GPU support:**
```bash
cargo build --release --features gpu
```

## Usage

### Basic Usage

Find an address ending with "pump":
```bash
./target/release/grinder --suffix pump
```

### Options

```
USAGE:
    grinder [OPTIONS]

OPTIONS:
    -s, --suffix <SUFFIX>      Suffix to search for [default: pump]
    -t, --threads <THREADS>    Number of CPU threads (0 = auto) [default: 0]
    -g, --gpu                  Enable GPU acceleration
    -i, --case-insensitive     Case-insensitive matching
    -n, --count <COUNT>        Number of addresses to find [default: 1]
    -o, --output <FILE>        Output file for found keypairs (JSON)
    -h, --help                 Print help
    -V, --version              Print version
```

### Examples

**Find 5 addresses ending with "pump":**
```bash
./target/release/grinder -s pump -n 5
```

**Case-insensitive search with GPU:**
```bash
./target/release/grinder -s PUMP -i --gpu
```

**Save results to file:**
```bash
./target/release/grinder -s pump -o results.json
```

**Use specific number of threads:**
```bash
./target/release/grinder -s pump -t 8
```

## Performance Tips

1. **Use release build** - Debug builds are significantly slower
2. **Enable GPU** - If you have a modern GPU, use `--gpu` for better performance
3. **Shorter suffixes** - Shorter suffixes are found faster:
   - 3 chars: ~seconds
   - 4 chars: ~minutes
   - 5 chars: ~hours
   - 6 chars: ~days

## Output Format

Found keypairs are displayed in the terminal and optionally saved to JSON:

```json
[
  {
    "address": "7xKXtg2CW87d97TXJSDpbD5jBkheTqA93HSEesK2pump",
    "private_key": "base58_encoded_64_byte_keypair"
  }
]
```

## Security Notes

- **Keep your private keys safe** - Anyone with the private key can access the wallet
- **Verify addresses** - Always double-check the address before using
- **Run locally** - Never use online vanity generators for real wallets

## How It Works

1. Generate random 32-byte seed
2. Derive Ed25519 keypair from seed
3. Base58 encode the public key (= Solana address)
4. Check if address ends with desired suffix
5. Repeat until match found

The probability of finding a specific suffix is approximately:
- Each character: ~1/58 chance (base58 alphabet)
- 4 characters: ~1/11,316,496 chance
- "pump": ~1/11.3 million keys checked

## License

MIT License

