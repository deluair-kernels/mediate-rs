use mediate_core::special::{bivariate_norm_cdf, chi2_pvalue, inv_norm_cdf, norm_cdf};
use mediate_core::{
    estimate_mediate, estimate_medsens, CoxTies, MediateConfig, MediationDataset, MediatorFamily,
    MedsensConfig, OutcomeFamily, SurvivalTarget, VceMode,
};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn norm(&mut self) -> f64 {
        let u1 = self.f64().max(1e-12);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    fn poisson(&mut self, lam: f64) -> f64 {
        let l = (-lam).exp();
        let mut k = 0;
        let mut p = 1.0;
        loop {
            k += 1;
            p *= self.f64();
            if p <= l || k > 200 {
                return (k - 1) as f64;
            }
        }
    }
}

fn generate_data_for_pairing(
    outcome_family: OutcomeFamily,
    mediator_family: MediatorFamily,
    n: usize,
    seed: u64,
) -> MediationDataset {
    let mut rng = Rng(seed);
    let mut t = Vec::with_capacity(n);
    let mut m = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut event = outcome_family.is_survival().then(|| Vec::with_capacity(n));
    let mut x = Vec::with_capacity(n);

    for _ in 0..n {
        let xi = rng.norm() * 0.6;
        let ti = if rng.f64() < 0.5 { 1.0 } else { 0.0 };
        let eta_m = 0.2 + 0.7 * ti + 0.4 * xi;
        let mi = match mediator_family {
            MediatorFamily::Linear => eta_m + 0.7 * rng.norm(),
            MediatorFamily::Logit => {
                let p = 1.0 / (1.0 + (-eta_m).exp());
                if rng.f64() < p {
                    1.0
                } else {
                    0.0
                }
            }
            MediatorFamily::Probit => {
                if rng.norm() < eta_m {
                    1.0
                } else {
                    0.0
                }
            }
            MediatorFamily::Poisson => rng.poisson((0.3 + 0.4 * ti + 0.2 * xi).exp()),
        };

        let eta_y = -0.3 + 0.5 * ti + 0.4 * mi + 0.15 * ti * mi + 0.3 * xi;
        match outcome_family {
            OutcomeFamily::Linear => y.push(eta_y + 0.8 * rng.norm()),
            OutcomeFamily::Logit => {
                let p = 1.0 / (1.0 + (-eta_y).exp());
                y.push(if rng.f64() < p { 1.0 } else { 0.0 });
            }
            OutcomeFamily::Probit => {
                y.push(if rng.norm() < eta_y { 1.0 } else { 0.0 });
            }
            OutcomeFamily::Poisson => {
                y.push(rng.poisson((0.1 + 0.3 * ti + 0.25 * mi + 0.05 * ti * mi + 0.2 * xi).exp()));
            }
            OutcomeFamily::Exponential => {
                let rate = eta_y.clamp(-5.0, 5.0).exp();
                let u = rng.f64().max(1e-12);
                let t_ev = -u.ln() / rate;
                let t_cens = 2.5 + 3.0 * rng.f64();
                let obs_t = t_ev.min(t_cens).max(1e-4);
                y.push(obs_t);
                if let Some(ref mut ev) = event {
                    ev.push(if t_ev <= t_cens { 1.0 } else { 0.0 });
                }
            }
            OutcomeFamily::WeibullPh | OutcomeFamily::CoxPh => {
                let p_shape = 1.4;
                let rate = eta_y.clamp(-5.0, 5.0).exp();
                let u = rng.f64().max(1e-12);
                let t_ev = (-u.ln() / rate).powf(1.0 / p_shape);
                let t_cens = 2.5 + 3.0 * rng.f64();
                let obs_t = t_ev.min(t_cens).max(1e-4);
                y.push(obs_t);
                if let Some(ref mut ev) = event {
                    ev.push(if t_ev <= t_cens { 1.0 } else { 0.0 });
                }
            }
            OutcomeFamily::WeibullAft => {
                let sigma = 0.7;
                let u = rng.f64().max(1e-12);
                let eps = (-u.ln()).ln();
                let t_ev = (eta_y + sigma * eps).clamp(-5.0, 5.0).exp();
                let t_cens = 3.0 + 4.0 * rng.f64();
                let obs_t = t_ev.min(t_cens).max(1e-4);
                y.push(obs_t);
                if let Some(ref mut ev) = event {
                    ev.push(if t_ev <= t_cens { 1.0 } else { 0.0 });
                }
            }
        }
        t.push(ti);
        m.push(mi);
        x.push(xi);
    }

    MediationDataset {
        y,
        event,
        m,
        t,
        x,
        p_x: 1,
        weights: None,
        clusters: None,
    }
}

#[test]
fn all_32_outcome_mediator_pairings_run_and_satisfy_identities() {
    let outcomes = [
        OutcomeFamily::Linear,
        OutcomeFamily::Logit,
        OutcomeFamily::Probit,
        OutcomeFamily::Poisson,
        OutcomeFamily::Exponential,
        OutcomeFamily::WeibullPh,
        OutcomeFamily::WeibullAft,
        OutcomeFamily::CoxPh,
    ];
    let mediators = [
        MediatorFamily::Linear,
        MediatorFamily::Logit,
        MediatorFamily::Probit,
        MediatorFamily::Poisson,
    ];

    for (oi, &of) in outcomes.iter().enumerate() {
        for (mi, &mf) in mediators.iter().enumerate() {
            let data = generate_data_for_pairing(of, mf, 450, 900 + (oi * 10 + mi) as u64);
            let cfg = MediateConfig {
                outcome_family: of,
                mediator_family: mf,
                interaction: true,
                survival_target: if of.is_survival() {
                    SurvivalTarget::SurvivalProb
                } else {
                    SurvivalTarget::ExpectedTime
                },
                survival_horizon: Some(1.0),
                cox_ties: if (oi + mi) % 2 == 0 {
                    CoxTies::Breslow
                } else {
                    CoxTies::Efron
                },
                vce_mode: VceMode::InfluenceFunction,
                ..MediateConfig::default()
            };
            let res = estimate_mediate(&data, &cfg).unwrap_or_else(|e| {
                panic!("pairing ({of:?}, {mf:?}) failed: {e}");
            });
            let te = res.effects.iter().find(|e| e.name == "TE").expect("TE");
            let pnde = res.effects.iter().find(|e| e.name == "PNDE").expect("PNDE");
            let tnde = res.effects.iter().find(|e| e.name == "TNDE").expect("TNDE");
            let pnie = res.effects.iter().find(|e| e.name == "PNIE").expect("PNIE");
            let tnie = res.effects.iter().find(|e| e.name == "TNIE").expect("TNIE");

            assert!(te.estimate.is_finite() && te.std_error > 0.0);
            assert!(pnde.std_error.is_finite() && pnde.std_error > 0.0);
            assert!(pnie.std_error.is_finite() && pnie.std_error > 0.0);
            assert!(
                (te.estimate - (pnde.estimate + tnie.estimate)).abs() < 1e-11,
                "TE != PNDE + TNIE on ({of:?}, {mf:?})"
            );
            assert!(
                (te.estimate - (pnie.estimate + tnde.estimate)).abs() < 1e-11,
                "TE != PNIE + TNDE on ({of:?}, {mf:?})"
            );
        }
    }
}

#[test]
fn medsens_linear_and_probit_critical_rho_exactness() {
    let data = generate_data_for_pairing(OutcomeFamily::Linear, MediatorFamily::Linear, 1200, 314);
    let sens = estimate_medsens(&data, &MedsensConfig::default()).expect("linear medsens failed");
    assert!(sens.rho_critical.is_finite());
    assert!(sens.rho_critical.abs() < 0.99);
    assert!((sens.r2_tilde_critical - sens.rho_critical * sens.rho_critical).abs() < 1e-14);
    let expected_r2_star =
        sens.r2_tilde_critical * (1.0 - sens.r2_mediator) * (1.0 - sens.r2_outcome);
    assert!((sens.r2_star_critical - expected_r2_star).abs() < 1e-14);

    // Midpoint rho=0 must equal baseline_nie_avg
    let p0 = sens
        .curve
        .iter()
        .find(|p| p.rho.abs() < 1e-12)
        .expect("rho=0 missing");
    assert!((p0.nie_avg - sens.baseline_nie_avg).abs() < 1e-12);

    // Nonlinear Linear x Probit sensitivity (control-function re-estimation)
    let lin_prob_data =
        generate_data_for_pairing(OutcomeFamily::Linear, MediatorFamily::Probit, 800, 515);
    let lin_prob_sens = estimate_medsens(
        &lin_prob_data,
        &MedsensConfig {
            outcome_family: OutcomeFamily::Linear,
            mediator_family: MediatorFamily::Probit,
            rho_step: 0.2,
            rho_max: 0.6,
            ..MedsensConfig::default()
        },
    )
    .expect("linear x probit medsens failed");
    // (0.6 / 0.2 + 1e-9).floor() = 3 -> 2*3 + 1 = 7 points
    assert_eq!(lin_prob_sens.curve.len(), 7);
    assert!(
        lin_prob_sens
            .curve
            .windows(2)
            .all(|w| w[0].nie_avg > w[1].nie_avg),
        "Linear x Probit nie_avg(rho) should decrease strictly monotonically with rho: {:?}",
        lin_prob_sens
            .curve
            .iter()
            .map(|p| (p.rho, p.nie_avg))
            .collect::<Vec<_>>()
    );
    assert!(
        lin_prob_sens.rho_critical.is_finite()
            && lin_prob_sens.rho_critical > 0.0
            && lin_prob_sens.rho_critical < 0.6,
        "Linear x Probit rho_critical should identify a valid crossing: {}",
        lin_prob_sens.rho_critical
    );

    // Nonlinear Probit x Probit sensitivity (bivariate probit conditional MLE)
    let prob_data =
        generate_data_for_pairing(OutcomeFamily::Probit, MediatorFamily::Probit, 800, 628);
    let prob_sens = estimate_medsens(
        &prob_data,
        &MedsensConfig {
            outcome_family: OutcomeFamily::Probit,
            mediator_family: MediatorFamily::Probit,
            rho_step: 0.2,
            rho_max: 0.8,
            ..MedsensConfig::default()
        },
    )
    .expect("probit x probit medsens failed");
    assert_eq!(prob_sens.curve.len(), 9);
    assert!(
        prob_sens
            .curve
            .windows(2)
            .all(|w| w[0].nie_avg > w[1].nie_avg),
        "Probit x Probit nie_avg(rho) should decrease strictly monotonically with rho: {:?}",
        prob_sens
            .curve
            .iter()
            .map(|p| (p.rho, p.nie_avg))
            .collect::<Vec<_>>()
    );
    assert!(
        prob_sens.rho_critical.is_finite()
            && prob_sens.rho_critical > 0.0
            && prob_sens.rho_critical < 0.8,
        "Probit x Probit rho_critical should identify a valid crossing: {}",
        prob_sens.rho_critical
    );
}

#[test]
fn special_functions_and_invalid_input_guards() {
    for &p in &[0.001, 0.025, 0.5, 0.975, 0.999] {
        let z = inv_norm_cdf(p);
        let p_back = norm_cdf(z);
        assert!((p - p_back).abs() < 1e-14, "norm roundtrip failed at {p}");
    }
    assert!((bivariate_norm_cdf(0.0, 0.0, 0.0) - 0.25).abs() < 1e-14);
    assert!((bivariate_norm_cdf(0.0, 0.0, 0.5) - 1.0 / 3.0).abs() < 1e-13);
    assert!((chi2_pvalue(3.841_458_820_694_124, 1) - 0.05).abs() < 1e-7);

    // Non-binary outcome rejected by Logit
    let bad = MediationDataset {
        y: vec![0.0, 1.0, 2.0, 0.0, 1.0, 0.0],
        event: None,
        m: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        t: vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        x: Vec::new(),
        p_x: 0,
        weights: None,
        clusters: None,
    };
    assert!(estimate_mediate(
        &bad,
        &MediateConfig {
            outcome_family: OutcomeFamily::Logit,
            ..MediateConfig::default()
        }
    )
    .is_err());

    // Collinear X rejected cleanly as SingularMatrix
    let singular = MediationDataset {
        y: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        event: None,
        m: vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        t: vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        x: vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0, 5.0, 10.0, 6.0, 12.0],
        p_x: 2,
        weights: None,
        clusters: None,
    };
    assert!(estimate_mediate(&singular, &MediateConfig::default()).is_err());
}
