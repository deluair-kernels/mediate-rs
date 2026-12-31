use std::fs;
use std::process::Command;

#[test]
fn cli_subcommands_and_error_exit_codes() {
    let bin = env!("CARGO_BIN_EXE_mediate");
    let dir = std::env::temp_dir();
    let in_path = dir.join("mediate_cli_test_input.json");
    let mult_path = dir.join("mediate_cli_test_mult.json");

    let single_json = r#"{
        "mode": "suite",
        "options": {
            "outcome_family": "linear",
            "mediator_family": "linear",
            "interaction": true,
            "vce": "if"
        },
        "data": {
            "t": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "m": [0.1, 0.9, 0.2, 1.1, -0.1, 0.8, 0.3, 1.2, 0.0, 0.95, 0.15, 1.05, -0.05, 0.85, 0.25, 1.15],
            "y": [1.0, 2.6, 1.2, 2.9, 0.8, 2.4, 1.3, 3.0, 0.9, 2.5, 1.1, 2.8, 0.85, 2.45, 1.25, 2.95],
            "x": [[0.1], [-0.2], [0.4], [-0.1], [0.2], [-0.3], [0.5], [0.0], [-0.4], [0.3], [0.2], [-0.1], [0.1], [-0.2], [0.3], [0.1]]
        }
    }"#;
    fs::write(&in_path, single_json).expect("write single input");

    let out_suite = Command::new(bin)
        .args([
            "run",
            "--input",
            in_path.to_str().expect("utf8 path"),
            "--threads",
            "2",
        ])
        .output()
        .expect("run suite");
    assert!(
        out_suite.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_suite.stderr)
    );
    let stdout_suite = String::from_utf8_lossy(&out_suite.stdout);
    assert!(stdout_suite.contains("\"single\""));
    assert!(stdout_suite.contains("\"med4way\""));
    assert!(stdout_suite.contains("\"medsens\""));

    let out_csv = Command::new(bin)
        .args([
            "med4way",
            "--input",
            in_path.to_str().expect("utf8 path"),
            "--format",
            "csv",
        ])
        .output()
        .expect("run med4way csv");
    assert!(out_csv.status.success());
    let csv_txt = String::from_utf8_lossy(&out_csv.stdout);
    assert!(csv_txt.starts_with("name,estimate,std_error,z_stat,p_value,ci_low,ci_high"));
    assert!(csv_txt.contains("INT_ref"));

    let mult_json = r#"{
        "options": {
            "pathway": "sequential",
            "outcome_family": "linear",
            "m1_family": "linear",
            "m2_family": "linear",
            "vce": "bootstrap",
            "bootstrap_reps": 24,
            "seed": 77
        },
        "data": {
            "t":  [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "m1": [0.1, 0.9, 0.2, 1.1, -0.1, 0.8, 0.3, 1.2, 0.0, 0.95, 0.15, 1.05, -0.05, 0.85, 0.25, 1.15, 0.05, 0.92, 0.12, 1.02],
            "m2": [0.25, 1.10, 0.15, 1.55, -0.05, 0.95, 0.50, 1.35, 0.12, 1.40, 0.30, 1.20, 0.08, 1.25, 0.42, 1.30, 0.18, 1.12, 0.27, 1.48],
            "y":  [1.05, 2.75, 1.15, 3.35, 0.65, 2.45, 1.55, 3.25, 0.92, 3.05, 1.25, 2.95, 0.82, 2.70, 1.42, 3.15, 0.98, 2.75, 1.20, 3.22],
            "x":  [[0.1], [-0.2], [0.4], [-0.1], [0.2], [-0.3], [0.5], [0.0], [-0.4], [0.3], [0.2], [-0.1], [0.1], [-0.2], [0.3], [0.1], [-0.2], [0.4], [-0.3], [0.2]]
        }
    }"#;
    fs::write(&mult_path, mult_json).expect("write mult input");
    let out_mult = Command::new(bin)
        .args([
            "multiple",
            "--input",
            mult_path.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("run multiple");
    assert!(
        out_mult.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_mult.stderr)
    );
    let stdout_mult = String::from_utf8_lossy(&out_mult.stdout);
    assert!(stdout_mult.contains("NIE_M1_seq_M2"));

    let bad_exit = Command::new(bin)
        .args(["single", "--input", "/nonexistent/path/does_not_exist.json"])
        .output()
        .expect("run bad path");
    assert!(!bad_exit.status.success());

    let _ = fs::remove_file(&in_path);
    let _ = fs::remove_file(&mult_path);
}
