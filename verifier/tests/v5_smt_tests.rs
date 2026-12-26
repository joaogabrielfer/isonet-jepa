use verifier::{
    check_loop_bisimulation_z3, check_v5_abv_z3, LoopBisimulationSpec, LoopSpec, SmtOutcome,
    V5BoolExpr, V5IntExpr, V5MemExpr, V5Program,
};

fn z3_bin() -> String {
    let venv_z3 = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join(".venv/bin/z3");
    if venv_z3.exists() {
        venv_z3.to_string_lossy().into_owned()
    } else {
        "z3".to_string()
    }
}

#[test]
fn v5_abv_proves_store_to_load_forwarding_and_dead_store() {
    let z3 = z3_bin();
    // 1. Store-to-load forwarding: Load(Store(m, i, v), i) == v
    let orig = V5Program {
        int_params: vec!["i".into(), "v".into()],
        mem_params: vec!["m".into()],
        guards: vec![],
        ret_int: Some(V5IntExpr::load(
            V5MemExpr::store(V5MemExpr::var("m"), V5IntExpr::var("i"), V5IntExpr::var("v")),
            V5IntExpr::var("i"),
        )),
        ret_mem: None,
    };
    let cand = V5Program {
        int_params: vec!["i".into(), "v".into()],
        mem_params: vec!["m".into()],
        guards: vec![],
        ret_int: Some(V5IntExpr::var("v")),
        ret_mem: None,
    };
    assert_eq!(
        check_v5_abv_z3(&orig, &cand, &z3, 2000, true).unwrap(),
        SmtOutcome::ProvenEquivalent
    );

    // 2. Dead-store elimination (extensional array equality!):
    //    Store(Store(m, i, v1), i, v2) == Store(m, i, v2)
    let ds_orig = V5Program {
        int_params: vec!["i".into(), "v1".into(), "v2".into()],
        mem_params: vec!["m".into()],
        guards: vec![],
        ret_int: None,
        ret_mem: Some(V5MemExpr::store(
            V5MemExpr::store(V5MemExpr::var("m"), V5IntExpr::var("i"), V5IntExpr::var("v1")),
            V5IntExpr::var("i"),
            V5IntExpr::var("v2"),
        )),
    };
    let ds_cand = V5Program {
        int_params: vec!["i".into(), "v1".into(), "v2".into()],
        mem_params: vec!["m".into()],
        guards: vec![],
        ret_int: None,
        ret_mem: Some(V5MemExpr::store(
            V5MemExpr::var("m"),
            V5IntExpr::var("i"),
            V5IntExpr::var("v2"),
        )),
    };
    assert_eq!(
        check_v5_abv_z3(&ds_orig, &ds_cand, &z3, 2000, true).unwrap(),
        SmtOutcome::ProvenEquivalent
    );
}

#[test]
fn v5_abv_guarded_bounds_check_elimination_and_non_aliasing() {
    let z3 = z3_bin();
    // 1. Bounds-check elimination requires guard `0 <= i < len`!
    let checked = V5Program {
        int_params: vec!["i".into(), "len".into()],
        mem_params: vec!["m".into()],
        guards: vec![],
        ret_int: Some(V5IntExpr::checked_load(
            V5MemExpr::var("m"),
            V5IntExpr::var("len"),
            V5IntExpr::var("i"),
        )),
        ret_mem: None,
    };
    let unchecked = V5Program {
        int_params: vec!["i".into(), "len".into()],
        mem_params: vec!["m".into()],
        guards: vec![],
        ret_int: Some(V5IntExpr::load(V5MemExpr::var("m"), V5IntExpr::var("i"))),
        ret_mem: None,
    };
    // Without guard -> MUST be Disproven (trap mismatch on OOB!)
    assert!(matches!(
        check_v5_abv_z3(&checked, &unchecked, &z3, 2000, true).unwrap(),
        SmtOutcome::Disproven { .. }
    ));

    // With guard `InBounds(i, len)` -> PROVEN!
    let mut checked_guarded = checked;
    checked_guarded.guards.push(V5BoolExpr::in_bounds(
        V5IntExpr::var("i"),
        V5IntExpr::var("len"),
    ));
    assert_eq!(
        check_v5_abv_z3(&checked_guarded, &unchecked, &z3, 2000, true).unwrap(),
        SmtOutcome::ProvenEquivalent
    );

    // 2. Non-aliasing load hoisting: Load(Store(m, j, v), i) == Load(m, i) iff i != j
    let alias_orig = V5Program {
        int_params: vec!["i".into(), "j".into(), "v".into()],
        mem_params: vec!["m".into()],
        guards: vec![],
        ret_int: Some(V5IntExpr::load(
            V5MemExpr::store(V5MemExpr::var("m"), V5IntExpr::var("j"), V5IntExpr::var("v")),
            V5IntExpr::var("i"),
        )),
        ret_mem: None,
    };
    let alias_cand = V5Program {
        int_params: vec!["i".into(), "j".into(), "v".into()],
        mem_params: vec!["m".into()],
        guards: vec![],
        ret_int: Some(V5IntExpr::load(V5MemExpr::var("m"), V5IntExpr::var("i"))),
        ret_mem: None,
    };
    assert!(matches!(
        check_v5_abv_z3(&alias_orig, &alias_cand, &z3, 2000, true).unwrap(),
        SmtOutcome::Disproven { .. }
    ));
    let mut alias_guarded = alias_orig;
    alias_guarded
        .guards
        .push(V5BoolExpr::ne(V5IntExpr::var("i"), V5IntExpr::var("j")));
    assert_eq!(
        check_v5_abv_z3(&alias_guarded, &alias_cand, &z3, 2000, true).unwrap(),
        SmtOutcome::ProvenEquivalent
    );
}

#[test]
fn v5_loop_bisimulation_proves_unbounded_strength_reduction_and_catches_bugs() {
    let z3 = z3_bin();
    // Unbounded loop strength reduction (for all 0 <= n <= 1_000_000):
    //   Orig: i_o = 0, acc_o = 0; while i_o < n { acc_o += i_o * 8; i_o += 1 }
    //   Cand: i_c = 0, acc_c = 0, str_c = 0; while i_c < n { acc_c += str_c; str_c += 8; i_c += 1 }
    let orig = LoopSpec {
        state_ints: vec!["i_o".into(), "acc_o".into()],
        init_ints: vec![V5IntExpr::Int(0), V5IntExpr::Int(0)],
        cond: V5BoolExpr::lt(V5IntExpr::var("i_o"), V5IntExpr::var("n")),
        step_ints: vec![
            V5IntExpr::add(V5IntExpr::var("i_o"), V5IntExpr::Int(1)),
            V5IntExpr::add(
                V5IntExpr::var("acc_o"),
                V5IntExpr::mul(V5IntExpr::var("i_o"), V5IntExpr::Int(8)),
            ),
        ],
        exit_val: V5IntExpr::var("acc_o"),
    };
    let cand = LoopSpec {
        state_ints: vec!["i_c".into(), "acc_c".into(), "str_c".into()],
        init_ints: vec![V5IntExpr::Int(0), V5IntExpr::Int(0), V5IntExpr::Int(0)],
        cond: V5BoolExpr::lt(V5IntExpr::var("i_c"), V5IntExpr::var("n")),
        step_ints: vec![
            V5IntExpr::add(V5IntExpr::var("i_c"), V5IntExpr::Int(1)),
            V5IntExpr::add(V5IntExpr::var("acc_c"), V5IntExpr::var("str_c")),
            V5IntExpr::add(V5IntExpr::var("str_c"), V5IntExpr::Int(8)),
        ],
        exit_val: V5IntExpr::var("acc_c"),
    };
    // Lock-step invariant: i_o == i_c && acc_o == acc_c && 0 <= i_o <= n && str_c == i_o * 8
    let inv = V5BoolExpr::and(
        V5BoolExpr::and(
            V5BoolExpr::eq(V5IntExpr::var("i_o"), V5IntExpr::var("i_c")),
            V5BoolExpr::eq(V5IntExpr::var("acc_o"), V5IntExpr::var("acc_c")),
        ),
        V5BoolExpr::and(
            V5BoolExpr::and(
                V5BoolExpr::le(V5IntExpr::Int(0), V5IntExpr::var("i_o")),
                V5BoolExpr::le(V5IntExpr::var("i_o"), V5IntExpr::var("n")),
            ),
            V5BoolExpr::eq(
                V5IntExpr::var("str_c"),
                V5IntExpr::mul(V5IntExpr::var("i_o"), V5IntExpr::Int(8)),
            ),
        ),
    );
    let guards = vec![
        V5BoolExpr::le(V5IntExpr::Int(0), V5IntExpr::var("n")),
        V5BoolExpr::le(V5IntExpr::var("n"), V5IntExpr::Int(1_000_000)),
    ];

    let spec = LoopBisimulationSpec {
        params: vec!["n".into()],
        guards: guards.clone(),
        orig: orig.clone(),
        cand: cand.clone(),
        invariant: inv.clone(),
    };
    let proof = check_loop_bisimulation_z3(&spec, &z3, 2000, true).unwrap();
    assert!(proof.proven, "expected valid loop bisimulation proof: {proof:?}");

    // Now test a buggy rewrite (`str_c += 4` instead of `8`): MUST fail the inductive step!
    let mut buggy_cand = cand;
    buggy_cand.step_ints[2] = V5IntExpr::add(V5IntExpr::var("str_c"), V5IntExpr::Int(4));
    let buggy_spec = LoopBisimulationSpec {
        params: vec!["n".into()],
        guards,
        orig,
        cand: buggy_cand,
        invariant: inv,
    };
    let buggy_proof = check_loop_bisimulation_z3(&buggy_spec, &z3, 2000, true).unwrap();
    assert!(!buggy_proof.proven);
    assert!(matches!(buggy_proof.step, SmtOutcome::Disproven { .. }));
}
