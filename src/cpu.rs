use crate::{GrindConfig, GrindResult};
use crossbeam_channel::Sender;
use ed25519_dalek::SigningKey;
use rand::rngs::SmallRng;
use rand::{RngCore, SeedableRng};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// CPU-based grinding function for a single thread
/// Supports both prefix and suffix matching
pub fn grind_cpu(
    _thread_id: usize,
    tx: Sender<GrindResult>,
    running: Arc<AtomicBool>,
    config: Arc<GrindConfig>,
    total_checked: Arc<AtomicU64>,
) {
    // Use a fast, thread-local RNG
    let mut rng = SmallRng::from_entropy();
    let mut seed = [0u8; 32];

    // Pre-compute for faster comparison
    let suffix_lower = config.suffix.to_lowercase();

    // Require prefixes to be specified
    if config.prefixes.is_empty() {
        eprintln!("Warning: No prefixes specified, thread exiting");
        return;
    }

    let mut local_count: u64 = 0;
    let batch_size = 10_000;

    while running.load(Ordering::Relaxed) {
        // Generate random seed
        rng.fill_bytes(&mut seed);

        // Create Ed25519 signing key from seed
        let signing_key = SigningKey::from_bytes(&seed);
        let verifying_key = signing_key.verifying_key();
        let public_key_bytes = verifying_key.as_bytes();

        // Encode to base58
        let address = bs58::encode(public_key_bytes).into_string();

        // Check suffix match first (faster to reject early)
        let suffix_matches = if config.case_insensitive {
            address.to_lowercase().ends_with(&suffix_lower)
        } else {
            address.ends_with(&config.suffix)
        };

        if suffix_matches {
            // Check prefix match - REQUIRED
            let addr_check = if config.case_insensitive {
                address.to_lowercase()
            } else {
                address.clone()
            };

            let mut matched_prefix: Option<String> = None;
            for prefix in &config.prefixes {
                if addr_check.starts_with(prefix) {
                    matched_prefix = Some(prefix.clone());
                    break;
                }
            }

            // Only store if prefix matched
            if let Some(prefix) = matched_prefix {
                // Construct the full keypair bytes (secret key || public key)
                let mut keypair_bytes = [0u8; 64];
                keypair_bytes[..32].copy_from_slice(&seed);
                keypair_bytes[32..].copy_from_slice(public_key_bytes);

                let result = GrindResult {
                    keypair_bytes,
                    address,
                    matched_prefix: Some(prefix),
                };

                // Try to send result, ignore if receiver is gone
                if tx.send(result).is_err() {
                    break;
                }
            }
        }

        local_count += 1;

        // Batch update global counter to reduce contention
        if local_count % batch_size == 0 {
            total_checked.fetch_add(batch_size, Ordering::Relaxed);
        }
    }

    // Final update for remaining count
    total_checked.fetch_add(local_count % batch_size, Ordering::Relaxed);
}

/// Optimized CPU grinder using batch processing
#[allow(dead_code)]
pub fn grind_cpu_batch(
    _thread_id: usize,
    tx: Sender<GrindResult>,
    running: Arc<AtomicBool>,
    config: Arc<GrindConfig>,
    total_checked: Arc<AtomicU64>,
) {
    let mut rng = SmallRng::from_entropy();
    let mut seeds: [[u8; 32]; 8] = [[0u8; 32]; 8];

    let suffix_lower = config.suffix.to_lowercase();

    // Require prefixes
    if config.prefixes.is_empty() {
        return;
    }

    let mut local_count: u64 = 0;
    let batch_size = 10_000;

    while running.load(Ordering::Relaxed) {
        // Generate 8 random seeds at once
        for seed in &mut seeds {
            rng.fill_bytes(seed);
        }

        // Process each seed
        for seed in &seeds {
            let signing_key = SigningKey::from_bytes(seed);
            let verifying_key = signing_key.verifying_key();
            let public_key_bytes = verifying_key.as_bytes();

            let address = bs58::encode(public_key_bytes).into_string();

            let suffix_matches = if config.case_insensitive {
                address.to_lowercase().ends_with(&suffix_lower)
            } else {
                address.ends_with(&config.suffix)
            };

            if suffix_matches {
                let addr_check = if config.case_insensitive {
                    address.to_lowercase()
                } else {
                    address.clone()
                };

                let mut matched_prefix: Option<String> = None;
                for prefix in &config.prefixes {
                    if addr_check.starts_with(prefix) {
                        matched_prefix = Some(prefix.clone());
                        break;
                    }
                }

                // Only store if prefix matched
                if let Some(prefix) = matched_prefix {
                    let mut keypair_bytes = [0u8; 64];
                    keypair_bytes[..32].copy_from_slice(seed);
                    keypair_bytes[32..].copy_from_slice(public_key_bytes);

                    let result = GrindResult {
                        keypair_bytes,
                        address,
                        matched_prefix: Some(prefix),
                    };

                    if tx.send(result).is_err() {
                        return;
                    }
                }
            }
        }

        local_count += 8;

        if local_count % batch_size == 0 {
            total_checked.fetch_add(batch_size, Ordering::Relaxed);

            if !running.load(Ordering::Relaxed) {
                break;
            }
        }
    }

    total_checked.fetch_add(local_count % batch_size, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_keypair_generation() {
        let mut rng = SmallRng::from_entropy();
        let mut seed = [0u8; 32];
        rng.fill_bytes(&mut seed);

        let signing_key = SigningKey::from_bytes(&seed);
        let verifying_key = signing_key.verifying_key();
        let public_key_bytes = verifying_key.as_bytes();

        let address = bs58::encode(public_key_bytes).into_string();
        assert!(!address.is_empty());
        assert!(address.len() >= 32 && address.len() <= 44);
    }

    #[test]
    fn test_suffix_matching() {
        let address = "SomeAddressEndingWithpump";
        assert!(address.ends_with("pump"));
        assert!(address.to_lowercase().ends_with("pump"));
    }

    #[test]
    fn test_prefix_matching() {
        let address = "aiSomeAddressHere";
        assert!(address.starts_with("ai"));
    }
}
