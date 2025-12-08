mod cpu;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
mod test_gpu;

use clap::Parser;
use colored::*;
use crossbeam_channel::{bounded, select, Receiver, Sender};
use indicatif::{ProgressBar, ProgressStyle};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Solana Vanity Address Grinder - Find addresses with prefix + suffix patterns
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Suffix to search for (e.g., "pump")
    #[arg(short, long, default_value = "pump")]
    suffix: String,

    /// Single prefix to search for
    #[arg(short, long)]
    prefix: Option<String>,

    /// File containing prefixes (one per line)
    #[arg(long, default_value = "prefix")]
    prefix_file: PathBuf,

    /// Number of CPU threads (0 = auto-detect)
    #[arg(short = 't', long, default_value = "0")]
    threads: usize,

    /// Disable GPU acceleration (GPU is auto-detected and enabled by default)
    #[arg(long)]
    no_gpu: bool,

    /// Case-insensitive matching
    #[arg(short = 'i', long)]
    case_insensitive: bool,

    /// Number of addresses to find (0 = infinite)
    #[arg(short = 'n', long, default_value = "0")]
    count: usize,

    /// Output directory for found keypairs (each prefix gets its own JSON)
    #[arg(short, long, default_value = "keypairs")]
    output_dir: String,

    /// Run GPU test to verify Ed25519 implementation
    #[arg(long)]
    test_gpu: bool,

    /// Run comprehensive GPU vs CPU verification tests
    #[arg(long)]
    verify_gpu: bool,
}

#[derive(Clone)]
pub struct GrindResult {
    pub keypair_bytes: [u8; 64],
    pub address: String,
    pub matched_prefix: Option<String>,
}

pub struct GrindConfig {
    pub suffix: String,
    pub prefixes: Vec<String>,
    pub case_insensitive: bool,
}

fn load_prefixes(path: &PathBuf) -> Vec<String> {
    let file = File::open(path).expect("Failed to open prefix file");
    let reader = BufReader::new(file);
    reader
        .lines()
        .filter_map(|line| {
            let line = line.ok()?.trim().to_string();
            if line.is_empty() {
                None
            } else {
                Some(line)
            }
        })
        .collect()
}

/// Track state for each prefix's JSON file
struct PrefixFileState {
    path: String,
    count: usize,
}

impl PrefixFileState {
    fn new(output_dir: &str, prefix: &str) -> Self {
        let path = format!("{}/{}.json", output_dir, prefix);
        // Don't create file yet - will be created on first save
        PrefixFileState { path, count: 0 }
    }

    fn save_result(&mut self, result: &GrindResult) {
        if self.count == 0 {
            // First result - create new file with JSON array start
            let mut file = File::create(&self.path).expect("Failed to create output file");
            writeln!(file, "[").unwrap();
            writeln!(file, "  {{").unwrap();
            writeln!(file, "    \"address\": \"{}\",", result.address).unwrap();
            writeln!(
                file,
                "    \"private_key\": \"{}\"",
                bs58::encode(&result.keypair_bytes).into_string()
            )
            .unwrap();
            write!(file, "  }}").unwrap();
            file.flush().unwrap();
        } else {
            // Append to existing file
            let mut file = OpenOptions::new()
                .append(true)
                .open(&self.path)
                .expect("Failed to open output file");

            writeln!(file, ",").unwrap();
            writeln!(file, "  {{").unwrap();
            writeln!(file, "    \"address\": \"{}\",", result.address).unwrap();
            writeln!(
                file,
                "    \"private_key\": \"{}\"",
                bs58::encode(&result.keypair_bytes).into_string()
            )
            .unwrap();
            write!(file, "  }}").unwrap();
            file.flush().unwrap();
        }

        self.count += 1;
    }

    fn finalize(&self) {
        if self.count > 0 {
            let mut file = OpenOptions::new()
                .append(true)
                .open(&self.path)
                .expect("Failed to open output file");
            writeln!(file, "\n]").unwrap();
        }
    }
}

fn main() {
    let args = Args::parse();

    // Run GPU test if requested
    #[cfg(feature = "gpu")]
    if args.test_gpu {
        match test_gpu::test_gpu_ed25519() {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("GPU test failed: {}", e);
                std::process::exit(1);
            }
        }
    }

    // Run comprehensive GPU verification if requested
    #[cfg(feature = "gpu")]
    if args.verify_gpu {
        match test_gpu::run_all_verification_tests() {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("GPU verification failed: {}", e);
                std::process::exit(1);
            }
        }
    }

    // Banner
    println!(
        "\n{}",
        "╔══════════════════════════════════════════════════════════════╗".bright_cyan()
    );
    println!(
        "{}",
        "║           SOLANA VANITY ADDRESS GRINDER                      ║".bright_cyan()
    );
    println!(
        "{}",
        "║              Prefix + Suffix Edition                         ║".bright_cyan()
    );
    println!(
        "{}",
        "╚══════════════════════════════════════════════════════════════╝".bright_cyan()
    );
    println!();

    // Load prefixes from file
    let mut prefixes: Vec<String> = load_prefixes(&args.prefix_file);
    println!(
        "{}  Loaded {} prefixes from '{}'",
        "📂".bright_yellow(),
        prefixes.len().to_string().bright_white(),
        args.prefix_file.display().to_string().bright_white()
    );

    // Add single prefix if specified
    if let Some(prefix) = &args.prefix {
        prefixes.push(prefix.clone());
    }

    // Require prefixes for grinding
    if prefixes.is_empty() {
        eprintln!(
            "{}  Error: No prefixes found in '{}'",
            "❌".bright_red(),
            args.prefix_file.display()
        );
        std::process::exit(1);
    }

    let suffix = if args.case_insensitive {
        args.suffix.to_lowercase()
    } else {
        args.suffix.clone()
    };

    // Store original prefixes for file naming before potential lowercase conversion
    let original_prefixes = prefixes.clone();

    if args.case_insensitive {
        prefixes = prefixes.iter().map(|p| p.to_lowercase()).collect();
    }

    // Display configuration
    println!(
        "{}  Suffix: {}",
        "🎯".bright_yellow(),
        suffix.bright_green().bold()
    );
    println!(
        "{}  Prefixes: {} patterns",
        "🎯".bright_yellow(),
        prefixes.len().to_string().bright_green()
    );
    if prefixes.len() <= 10 {
        for p in &original_prefixes {
            println!("      - {} → {}.json", p.bright_cyan(), p.bright_white());
        }
    } else {
        for p in original_prefixes.iter().take(5) {
            println!("      - {} → {}.json", p.bright_cyan(), p.bright_white());
        }
        println!("      ... and {} more", prefixes.len() - 5);
    }

    println!(
        "{}  Case sensitive: {}",
        "📝".bright_yellow(),
        (!args.case_insensitive).to_string().bright_white()
    );

    let num_threads = if args.threads == 0 {
        num_cpus::get()
    } else {
        args.threads
    };

    println!(
        "{}  CPU threads: {}",
        "🔧".bright_yellow(),
        num_threads.to_string().bright_white()
    );

    // Auto-detect GPU (enabled by default unless --no-gpu)
    #[cfg(feature = "gpu")]
    let gpu_available = !args.no_gpu && gpu::is_gpu_available();
    #[cfg(not(feature = "gpu"))]
    let gpu_available = false;

    if args.no_gpu {
        println!(
            "{}  GPU: {} (disabled by user)",
            "⚠️ ".bright_yellow(),
            "disabled".bright_yellow()
        );
    } else if gpu_available {
        #[cfg(feature = "gpu")]
        {
            let gpu_name = gpu::get_gpu_info().unwrap_or_else(|| "Unknown".to_string());
            println!(
                "{}  GPU: {} ({})",
                "🚀".bright_yellow(),
                "enabled".bright_green(),
                gpu_name.bright_white()
            );
        }
    } else {
        #[cfg(feature = "gpu")]
        println!(
            "{}  GPU: {} (no compatible device found)",
            "⚠️ ".bright_yellow(),
            "not available".bright_yellow()
        );
        #[cfg(not(feature = "gpu"))]
        println!(
            "{}  GPU: {} (compile with --features gpu)",
            "⚠️ ".bright_yellow(),
            "not available".bright_yellow()
        );
    }

    let target_str = if args.count == 0 {
        "∞ (infinite)".to_string()
    } else {
        args.count.to_string()
    };
    println!(
        "{}  Target count: {}",
        "🎯".bright_yellow(),
        target_str.bright_white()
    );
    println!(
        "{}  Output: {}/{{prefix}}.json",
        "💾".bright_yellow(),
        args.output_dir.bright_white()
    );
    println!();

    // Create output directory
    std::fs::create_dir_all(&args.output_dir).expect("Failed to create output directory");

    // Initialize prefix file states
    let mut prefix_files: HashMap<String, PrefixFileState> = HashMap::new();
    for prefix in &original_prefixes {
        prefix_files.insert(
            prefix.to_lowercase(),
            PrefixFileState::new(&args.output_dir, prefix),
        );
    }

    // Setup channels and shared state
    let (result_tx, result_rx): (Sender<GrindResult>, Receiver<GrindResult>) = bounded(100);
    let running = Arc::new(AtomicBool::new(true));
    let found_count = Arc::new(AtomicU64::new(0));
    let total_checked = Arc::new(AtomicU64::new(0));

    let config = Arc::new(GrindConfig {
        suffix: suffix.clone(),
        prefixes: prefixes.clone(),
        case_insensitive: args.case_insensitive,
    });

    // Setup Ctrl+C handler
    let running_ctrlc = running.clone();
    ctrlc::set_handler(move || {
        println!("\n\n{}  Stopping...", "⏹️ ".bright_yellow());
        running_ctrlc.store(false, Ordering::SeqCst);
    })
    .expect("Error setting Ctrl-C handler");

    // Setup progress display
    let spinner_style = ProgressStyle::default_spinner()
        .template("{spinner:.cyan} {msg}")
        .unwrap();

    let progress = ProgressBar::new_spinner();
    progress.set_style(spinner_style);
    progress.enable_steady_tick(Duration::from_millis(100));

    let start_time = Instant::now();
    let mut handles = vec![];

    // Use GPU-only mode if GPU is available, otherwise use CPU
    #[cfg(feature = "gpu")]
    let use_cpu = !gpu_available;
    #[cfg(not(feature = "gpu"))]
    let use_cpu = true;

    if use_cpu {
        // Start CPU grinding threads (only when no GPU)
        for thread_id in 0..num_threads {
            let tx = result_tx.clone();
            let running = running.clone();
            let config = config.clone();
            let total_checked = total_checked.clone();

            let handle = std::thread::spawn(move || {
                cpu::grind_cpu(thread_id, tx, running, config, total_checked);
            });
            handles.push(handle);
        }
    }

    // Start GPU grinding if available (GPU-only mode for maximum performance)
    #[cfg(feature = "gpu")]
    if gpu_available {
        let tx = result_tx.clone();
        let running = running.clone();
        let config = config.clone();
        let total_checked = total_checked.clone();

        let handle = std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                gpu::grind_multi_gpu(tx, running, config, total_checked)
            }));
            
            match result {
                Ok(Ok(())) => {}
                Ok(Err(e)) => eprintln!("⚠️  GPU error: {}", e),
                Err(_) => eprintln!("⚠️  GPU thread panicked"),
            }
        });
        handles.push(handle);
    }

    drop(result_tx); // Close sender so receiver knows when all threads are done

    // Progress update thread
    let total_checked_progress = total_checked.clone();
    let found_count_progress = found_count.clone();
    let running_progress = running.clone();
    let progress_clone = progress.clone();
    let progress_handle = std::thread::spawn(move || {
        while running_progress.load(Ordering::Relaxed) {
            let checked = total_checked_progress.load(Ordering::Relaxed);
            let found = found_count_progress.load(Ordering::Relaxed);
            let elapsed = start_time.elapsed().as_secs_f64();
            let rate = if elapsed > 0.0 {
                checked as f64 / elapsed
            } else {
                0.0
            };
            progress_clone.set_message(format!(
                "Found: {} | Checked: {} | Rate: {:.0} keys/sec | Elapsed: {:.1}s",
                found,
                format_number(checked),
                rate,
                elapsed
            ));
            std::thread::sleep(Duration::from_millis(100));
        }
    });

    // Collect results
    let mut total_results: usize = 0;
    let target_count = args.count;
    let output_dir = args.output_dir.clone();

    // Track counts per prefix
    let mut prefix_counts: HashMap<String, usize> = HashMap::new();

    loop {
        select! {
            recv(result_rx) -> msg => {
                match msg {
                    Ok(result) => {
                        let count = found_count.fetch_add(1, Ordering::SeqCst) + 1;
                        total_results += 1;

                        // Get the matched prefix
                        if let Some(ref prefix) = result.matched_prefix {
                            let prefix_key = prefix.to_lowercase();

                            // Save to prefix-specific JSON file
                            if let Some(file_state) = prefix_files.get_mut(&prefix_key) {
                                file_state.save_result(&result);
                            }

                            // Update count for this prefix
                            *prefix_counts.entry(prefix_key.clone()).or_insert(0) += 1;

                            progress.suspend(|| {
                                println!("\n{} Found #{}: {}",
                                    "✅".bright_green(),
                                    count.to_string().bright_yellow(),
                                    result.address.bright_green().bold()
                                );
                                println!("   Prefix: {} → Saved to: {}/{}.json",
                                    prefix.bright_cyan(),
                                    output_dir,
                                    prefix
                                );
                            });
                        }

                        if target_count > 0 && count as usize >= target_count {
                            running.store(false, Ordering::SeqCst);
                            break;
                        }
                    }
                    Err(_) => break, // All senders dropped
                }
            }
        }

        if !running.load(Ordering::Relaxed) {
            break;
        }
    }

    // Stop all threads
    running.store(false, Ordering::SeqCst);

    // Wait for threads to finish
    for handle in handles {
        let _ = handle.join();
    }
    let _ = progress_handle.join();

    progress.finish_and_clear();

    // Finalize all JSON files
    for (_, file_state) in &prefix_files {
        file_state.finalize();
    }

    // Final stats
    let elapsed = start_time.elapsed();
    let total = total_checked.load(Ordering::Relaxed);
    let rate = total as f64 / elapsed.as_secs_f64();

    println!("\n{}", "═".repeat(60).bright_cyan());
    println!("{}  Final Statistics:", "📊".bright_yellow());
    println!("   Total checked: {}", format_number(total).bright_white());
    println!("   Time elapsed: {:.2}s", elapsed.as_secs_f64());
    println!("   Average rate: {:.0} keys/sec", rate);
    println!(
        "   Total addresses found: {}",
        total_results.to_string().bright_green()
    );

    // Show per-prefix counts
    if !prefix_counts.is_empty() {
        println!("\n{}  Results per prefix:", "📁".bright_yellow());
        let mut sorted_counts: Vec<_> = prefix_counts.iter().collect();
        sorted_counts.sort_by(|a, b| b.1.cmp(a.1));
        for (prefix, count) in sorted_counts {
            if *count > 0 {
                println!(
                    "   {}.json: {} addresses",
                    prefix.bright_cyan(),
                    count.to_string().bright_green()
                );
            }
        }
    }

    println!("{}", "═".repeat(60).bright_cyan());
    println!();
}

fn format_number(n: u64) -> String {
    let s = n.to_string();
    let mut result = String::new();
    for (i, c) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            result.push(',');
        }
        result.push(c);
    }
    result.chars().rev().collect()
}
