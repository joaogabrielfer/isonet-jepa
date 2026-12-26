use core_lang::{verify_memory_plan, AllocKind, MemOp, MemoryCheckError, V5Tactic};

#[test]
fn accepts_valid_borrow_reuse_and_scoped_arena_plan() {
    let params = vec![
        ("board".to_string(), AllocKind::Borrowed),
        ("old_node".to_string(), AllocKind::LinearOwned),
    ];
    let ops = vec![
        // Read borrowed param (zero Value::clone, zero free!)
        MemOp::Read { var: "board".into() },
        MemOp::BorrowCall { var: "board".into() },
        // Scoped bump arena for scratch cells (zero malloc/cfree per object!)
        MemOp::EnterRegion { region_id: 1 },
        MemOp::Alloc {
            dst: "tmp_cell".into(),
            kind: AllocKind::Arena { region_id: 1 },
        },
        MemOp::Read { var: "tmp_cell".into() },
        MemOp::ExitRegion { region_id: 1 },
        // Perceus++ in-place reuse of dead linear cell -> returned cleanly!
        MemOp::Reuse {
            dead_var: "old_node".into(),
            dst: "new_node".into(),
        },
        MemOp::Return { var: "new_node".into() },
    ];
    assert_eq!(verify_memory_plan(&params, &ops), Ok(()));
}

#[test]
fn rejects_use_after_free_double_free_leak_and_escaping_arena_pointer() {
    // 1. Use-after-free after manual Free
    let uaf = vec![
        MemOp::Alloc {
            dst: "x".into(),
            kind: AllocKind::LinearOwned,
        },
        MemOp::Free { var: "x".into() },
        MemOp::Read { var: "x".into() },
    ];
    assert_eq!(
        verify_memory_plan(&[], &uaf),
        Err(MemoryCheckError::UseAfterFreeOrMove("x".into()))
    );

    // 2. Double-free
    let df = vec![
        MemOp::Alloc {
            dst: "x".into(),
            kind: AllocKind::LinearOwned,
        },
        MemOp::Free { var: "x".into() },
        MemOp::Free { var: "x".into() },
    ];
    assert_eq!(
        verify_memory_plan(&[], &df),
        Err(MemoryCheckError::InvalidFree("x".into()))
    );

    // 3. Escaping arena pointer returned out of function
    let esc_ret = vec![
        MemOp::EnterRegion { region_id: 7 },
        MemOp::Alloc {
            dst: "a".into(),
            kind: AllocKind::Arena { region_id: 7 },
        },
        MemOp::Return { var: "a".into() },
        MemOp::ExitRegion { region_id: 7 },
    ];
    assert_eq!(
        verify_memory_plan(&[], &esc_ret),
        Err(MemoryCheckError::EscapingArenaPointer {
            var: "a".into(),
            region_id: 7,
        })
    );

    // 4. Escaping arena pointer stored into longer-lived outer heap object
    let esc_store = vec![
        MemOp::Alloc {
            dst: "outer".into(),
            kind: AllocKind::LinearOwned,
        },
        MemOp::EnterRegion { region_id: 2 },
        MemOp::Alloc {
            dst: "inner".into(),
            kind: AllocKind::Arena { region_id: 2 },
        },
        MemOp::StoreRef {
            target: "outer".into(),
            val: "inner".into(),
        },
        MemOp::ExitRegion { region_id: 2 },
        MemOp::Free { var: "outer".into() },
    ];
    assert_eq!(
        verify_memory_plan(&[], &esc_store),
        Err(MemoryCheckError::EscapingArenaPointer {
            var: "inner".into(),
            region_id: 2,
        })
    );

    // 5. Memory leak of LinearOwned variable
    let leak = vec![MemOp::Alloc {
        dst: "leaked".into(),
        kind: AllocKind::LinearOwned,
    }];
    assert_eq!(
        verify_memory_plan(&[], &leak),
        Err(MemoryCheckError::MemoryLeak("leaked".into()))
    );
}

#[test]
fn v5_tactics_roundtrip_json() {
    let schedule = vec![
        V5Tactic::UnboxParam {
            fn_id: 12,
            param_idx: 0,
        },
        V5Tactic::BorrowParam {
            fn_id: 12,
            param_idx: 1,
        },
        V5Tactic::PromoteArena {
            region_id: 1,
            alloc_vars: vec!["tmp_cell".into()],
        },
        V5Tactic::GuardUnique {
            var: "board".into(),
            loop_id: 3,
        },
        V5Tactic::VectorizeLoop {
            loop_id: 3,
            width: 4,
        },
    ];
    let json = serde_json::to_string(&schedule).unwrap();
    let back: Vec<V5Tactic> = serde_json::from_str(&json).unwrap();
    assert_eq!(schedule, back);
}
