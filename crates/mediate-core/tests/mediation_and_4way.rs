use mediate_core::{
    estimate_med4way, estimate_medeff, estimate_mediate, estimate_multiple_mediate, Med4WayConfig,
    MedeffConfig, MediateConfig, MediationDataset, MediatorFamily, MultipleMediateConfig,
    MultipleMediationDataset, MultiplePathway, OutcomeFamily, VceMode,
};

struct TestRng(u64);
impl TestRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn gen_linear_interaction_data(n: usize, seed: u64) -> MediationDataset {
    let mut rng = TestRng(seed);
    let mut t = Vec::with_capacity(n);
    let mut m = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n * 2);
    let mut clusters = Vec::with_capacity(n);

    for i in 0..n {
        let x1 = rng.normal();
        let x2 = 0.5 * x1 + 0.8 * rng.normal();
        let p_t = 1.0 / (1.0 + (-(-0.2 + 0.4 * x1)).exp());
        let ti = if rng.next_f64() < p_t { 1.0 } else { 0.0 };
        let mi = 0.4 + 0.8 * ti + 0.5 * x1 - 0.3 * x2 + 0.7 * rng.normal();
        let yi =
            1.2 + 0.9 * ti + 0.7 * mi + 0.45 * ti * mi + 0.6 * x1 + 0.25 * x2 + 0.8 * rng.normal();

        t.push(ti);
        m.push(mi);
        y.push(yi);
        x.push(x1);
        x.push(x2);
        clusters.push((i / 20) as u64);
    }

    MediationDataset {
        y,
        event: None,
        m,
        t,
        x,
        p_x: 2,
        weights: None,
        clusters: Some(clusters),
    }
}

fn find_eff<'a>(
    list: &'a [mediate_core::EffectEstimate],
    name: &str,
) -> &'a mediate_core::EffectEstimate {
    list.iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("missing effect {name}"))
}

#[test]
fn linear_linear_exact_identities_and_4way_parity() {
    let data = gen_linear_interaction_data(2500, 101);
    let mut cfg = MediateConfig {
        outcome_family: OutcomeFamily::Linear,
        mediator_family: MediatorFamily::Linear,
        interaction: true,
        m_control: 0.5,
        vce_mode: VceMode::DeltaMethod,
        robust_se: false,
        ..MediateConfig::default()
    };
    let med_res = estimate_mediate(&data, &cfg).expect("single mediate failed");

    let te = find_eff(&med_res.effects, "TE").estimate;
    let pnde = find_eff(&med_res.effects, "PNDE").estimate;
    let tnde = find_eff(&med_res.effects, "TNDE").estimate;
    let pnie = find_eff(&med_res.effects, "PNIE").estimate;
    let tnie = find_eff(&med_res.effects, "TNIE").estimate;
    let cde = find_eff(&med_res.effects, "CDE").estimate;

    assert!((te - (pnde + tnie)).abs() < 1e-12);
    assert!((te - (pnie + tnde)).abs() < 1e-12);

    // Check DGP recovery (beta1=0.9, beta2=0.7, beta3=0.45, alpha1=0.8)
    assert!((cde - (0.9 + 0.45 * 0.5)).abs() < 0.12);
    assert!((pnie - 0.7 * 0.8).abs() < 0.12);
    assert!((tnie - (0.7 + 0.45) * 0.8).abs() < 0.12);

    // Check med4way exact analytical vs general IF/Delta
    let m4_cfg = Med4WayConfig {
        m_control: 0.5,
        vce_mode: VceMode::DeltaMethod,
        robust_se: false,
        ..Med4WayConfig::default()
    };
    let m4 = estimate_med4way(&data, &m4_cfg).expect("med4way failed");
    assert!(m4.identity_residual < 1e-12);
    assert!((find_eff(&m4.decomposition, "TE").estimate - te).abs() < 1e-12);
    assert!((find_eff(&m4.decomposition, "CDE").estimate - cde).abs() < 1e-12);
    assert!((find_eff(&m4.decomposition, "PIE").estimate - pnie).abs() < 1e-12);
    assert!((find_eff(&m4.decomposition, "INT_med").estimate - (tnie - pnie)).abs() < 1e-12);
    assert!((find_eff(&m4.decomposition, "INT_ref").estimate - (pnde - cde)).abs() < 1e-12);

    // Compare analytical 4-way delta SE vs bootstrap SE
    let m4_boot = estimate_med4way(
        &MediationDataset {
            clusters: None,
            ..data.clone()
        },
        &Med4WayConfig {
            vce_mode: VceMode::Bootstrap,
            bootstrap_reps: 150,
            threads: 4,
            ..m4_cfg
        },
    )
    .expect("med4way bootstrap failed");
    for name in ["TE", "CDE", "INT_ref", "INT_med", "PIE"] {
        let se_ana = find_eff(&m4.decomposition, name).std_error;
        let se_boot = find_eff(&m4_boot.decomposition, name).std_error;
        let ratio = (se_ana / se_boot).max(se_boot / se_ana);
        assert!(
            ratio < 1.35,
            "SE mismatch on {name}: analytical={se_ana}, bootstrap={se_boot}"
        );
    }

    // Compare IF VCE vs Cluster Bootstrap VCE
    cfg.vce_mode = VceMode::InfluenceFunction;
    let if_res = estimate_mediate(&data, &cfg).expect("IF mediate failed");
    cfg.vce_mode = VceMode::Bootstrap;
    cfg.bootstrap_reps = 150;
    cfg.threads = 4;
    let boot_res = estimate_mediate(&data, &cfg).expect("cluster bootstrap mediate failed");
    for name in ["TE", "PNDE", "PNIE", "TNIE"] {
        let se_if = find_eff(&if_res.effects, name).std_error;
        let se_bt = find_eff(&boot_res.effects, name).std_error;
        let ratio = (se_if / se_bt).max(se_bt / se_if);
        assert!(
            ratio < 1.35,
            "Cluster IF vs Bootstrap mismatch on {name}: if={se_if}, boot={se_bt}"
        );
    }
}

#[test]
fn dual_mediator_parallel_and_sequential_recovery() {
    let n = 3000;
    let mut rng = TestRng(404);
    let mut t = Vec::with_capacity(n);
    let mut m1 = Vec::with_capacity(n);
    let mut m2 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);

    // DGP:
    //   M1 = 0.2 + 0.8*T + 0.4*X + e1
    //   M2 = 0.1 + 0.5*T + 0.6*M1 + 0.3*X + e2  (sequential!)
    //   Y  = 1.0 + 0.7*T + 0.5*M1 + 0.9*M2 + 0.4*X + e_y
    // Exact sequential path decomposition:
    //   PDE = 0.7
    //   T -> M1 -> Y = 0.8 * 0.5 = 0.40
    //   T -> M1 -> M2 -> Y = 0.8 * 0.6 * 0.9 = 0.432
    //   T -> M2 -> Y = 0.5 * 0.9 = 0.45
    //   NIE_M1_total = 0.40 + 0.432 = 0.832
    //   NIE_joint = 0.832 + 0.45 = 1.282
    //   TE = 0.7 + 1.282 = 1.982
    for _ in 0..n {
        let xi = rng.normal();
        let ti = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        let m1i = 0.2 + 0.8 * ti + 0.4 * xi + 0.6 * rng.normal();
        let m2i = 0.1 + 0.5 * ti + 0.6 * m1i + 0.3 * xi + 0.6 * rng.normal();
        let yi = 1.0 + 0.7 * ti + 0.5 * m1i + 0.9 * m2i + 0.4 * xi + 0.7 * rng.normal();
        t.push(ti);
        m1.push(m1i);
        m2.push(m2i);
        y.push(yi);
        x.push(xi);
    }

    let mdata = MultipleMediationDataset {
        y,
        event: None,
        m1,
        m2,
        t,
        x,
        p_x: 1,
        weights: None,
        clusters: None,
    };

    let seq_cfg = MultipleMediateConfig {
        pathway: MultiplePathway::Sequential,
        interaction_tm: true,
        interaction_m1m2: false,
        interaction_m2_tm1: false,
        ..MultipleMediateConfig::default()
    };
    let seq_res = estimate_multiple_mediate(&mdata, &seq_cfg).expect("sequential failed");
    let te = find_eff(&seq_res.effects, "TE").estimate;
    let pde = find_eff(&seq_res.effects, "PDE").estimate;
    let m1_tot = find_eff(&seq_res.effects, "NIE_M1_total").estimate;
    let m1_dir = find_eff(&seq_res.effects, "NIE_M1_direct").estimate;
    let m1_seq = find_eff(&seq_res.effects, "NIE_M1_seq_M2").estimate;
    let m2_dir = find_eff(&seq_res.effects, "NIE_M2_direct").estimate;
    let joint = find_eff(&seq_res.effects, "NIE_joint").estimate;

    assert!((te - (pde + joint)).abs() < 1e-11);
    assert!((m1_tot - (m1_dir + m1_seq)).abs() < 1e-11);
    assert!((joint - (m1_tot + m2_dir)).abs() < 1e-11);
    assert!((pde - 0.7).abs() < 0.12);
    assert!((m1_dir - 0.40).abs() < 0.12);
    assert!((m1_seq - 0.432).abs() < 0.12);
    assert!((m2_dir - 0.45).abs() < 0.12);

    // Also test Parallel pathway on parallel DGP
    let par_cfg = MultipleMediateConfig {
        pathway: MultiplePathway::Parallel,
        ..seq_cfg
    };
    let par_res = estimate_multiple_mediate(&mdata, &par_cfg).expect("parallel failed");
    let par_te = find_eff(&par_res.effects, "TE").estimate;
    assert!((par_te - te).abs() < 0.15);

    // Verify true parallel pairs/cluster bootstrap on `mediate multiple`
    let boot_cfg_a = MultipleMediateConfig {
        vce_mode: VceMode::Bootstrap,
        bootstrap_reps: 80,
        seed: 12345,
        threads: 4,
        ..seq_cfg.clone()
    };
    let boot_cfg_b = MultipleMediateConfig {
        bootstrap_reps: 140,
        seed: 98765,
        ..boot_cfg_a.clone()
    };
    let boot_a =
        estimate_multiple_mediate(&mdata, &boot_cfg_a).expect("multiple bootstrap A failed");
    let boot_b =
        estimate_multiple_mediate(&mdata, &boot_cfg_b).expect("multiple bootstrap B failed");

    for nm in ["TE", "PDE", "NIE_M1_seq_M2", "NIE_M2_direct"] {
        let se_delta = find_eff(&seq_res.effects, nm).std_error;
        let se_ba = find_eff(&boot_a.effects, nm).std_error;
        let se_bb = find_eff(&boot_b.effects, nm).std_error;
        assert!(se_ba > 0.0 && se_bb > 0.0);
        assert!(
            (se_ba - se_bb).abs() > 1e-6,
            "bootstrap SE on {nm} should vary with bootstrap_reps/seed"
        );
        let ratio = (se_delta / se_bb).max(se_bb / se_delta);
        assert!(
            ratio < 1.35,
            "multiple Delta vs Bootstrap SE mismatch on {nm}: delta={se_delta}, boot={se_bb}"
        );
    }

    // Cluster bootstrap on `mediate multiple`
    let clusters: Vec<u64> = (0..n).map(|i| (i / 25) as u64).collect();
    let mdata_cl = MultipleMediationDataset {
        clusters: Some(clusters),
        ..mdata
    };
    let cl_boot =
        estimate_multiple_mediate(&mdata_cl, &boot_cfg_a).expect("cluster multiple boot failed");
    assert!(find_eff(&cl_boot.effects, "TE").std_error > 0.0);
}

#[test]
fn medeff_quasi_bayesian_matches_analytical_effects() {
    let data = gen_linear_interaction_data(1500, 777);
    let base = MediateConfig {
        vce_mode: VceMode::DeltaMethod,
        robust_se: false,
        ..MediateConfig::default()
    };
    let exact = estimate_mediate(&data, &base).expect("exact mediate failed");
    let mc = estimate_medeff(&data, &MedeffConfig { base, sims: 800 }).expect("medeff failed");

    let acme_ctrl = find_eff(&mc.effects, "ACME_control");
    let pnie = find_eff(&exact.effects, "PNIE");
    assert!((acme_ctrl.estimate - pnie.estimate).abs() < 0.02);
    assert!((acme_ctrl.std_error - pnie.std_error).abs() < 0.02);

    let te_mc = find_eff(&mc.effects, "TE");
    let te_ex = find_eff(&exact.effects, "TE");
    assert!((te_mc.estimate - te_ex.estimate).abs() < 0.02);
}
