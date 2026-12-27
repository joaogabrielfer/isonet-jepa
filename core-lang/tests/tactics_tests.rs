use core_lang::{
    verify_fn_memory_plan, verify_memory_plan, AllocKind, AllocMode, FnMemoryPlan, MemOp,
    MemoryCheckError, MemoryOp, MemoryPlan, ParamMode, V5Tactic,
};
use std::collections::BTreeMap;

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

#[test]
fn memory_plan_json_roundtrip_and_hash_precedence() {
    let hash_entry = FnMemoryPlan {
        param_modes: vec![ParamMode::Borrowed, ParamMode::Owned],
        alloc_modes: BTreeMap::from([
            (2, AllocMode::Stack),
            (3, AllocMode::Arena { region_id: 5 }),
            (4, AllocMode::Reuse { source_local: 1 }),
        ]),
        unbox_return: Some(true),
        drop_points: BTreeMap::from([(2, 3), (3, 4)]),
    };
    let name_entry = FnMemoryPlan {
        param_modes: vec![ParamMode::Owned],
        alloc_modes: BTreeMap::from([(1, AllocMode::Heap)]),
        unbox_return: None,
        drop_points: BTreeMap::new(),
    };
    let plan = MemoryPlan {
        schema_version: 1,
        by_hash: BTreeMap::from([("abc123".to_string(), hash_entry.clone())]),
        by_name: BTreeMap::from([
            ("hot".to_string(), name_entry.clone()),
            ("cold".to_string(), FnMemoryPlan::default()),
        ]),
    };

    // Serde round-trip.
    let json = serde_json::to_string(&plan).unwrap();
    let parsed = MemoryPlan::from_json(&json).unwrap();
    assert_eq!(parsed, plan);

    // Same name present in by_hash and by_name: hash wins.
    assert_eq!(parsed.entry_for("abc123", "hot"), Some(&hash_entry));
    // Name fallback when hash misses.
    assert_eq!(parsed.entry_for("missing", "hot"), Some(&name_entry));
    assert_eq!(parsed.entry_for("", "hot"), Some(&name_entry));
    assert_eq!(parsed.entry_for("abc123", ""), Some(&hash_entry));
    assert_eq!(parsed.entry_for("missing", "missing"), None);
    assert_eq!(parsed.entry_for("", ""), None);

    // Milo-style JSON: tagged AllocMode, snake_case ParamMode, unknown fields ignored,
    // and null maps tolerated.
    let raw = r#"{
      "schema_version": 2,
      "summary": {"num_functions": 1},
      "defaults": {"unbox_return": true},
      "by_hash": {
        "abc123": {
          "name": "hot",
          "pass_probs": {"reuse": 0.9},
          "param_modes": ["borrowed", "owned"],
          "alloc_modes": {
            "2": {"kind": "stack"},
            "3": {"kind": "arena", "region_id": 5},
            "4": {"kind": "reuse", "source_local": 1}
          },
          "unbox_return": true,
          "drop_points": {"2": 3, "3": 4}
        }
      },
      "by_name": null
    }"#;
    let parsed_raw = MemoryPlan::from_json(raw).unwrap();
    assert_eq!(parsed_raw.schema_version, 2);
    assert_eq!(parsed_raw.entry_for("abc123", "hot"), Some(&hash_entry));
    assert_eq!(parsed_raw.entry_for("abc123", "any"), Some(&hash_entry));
    assert!(parsed_raw.by_name.is_empty());

    assert!(MemoryPlan::from_json("{").is_err());
    assert!(MemoryPlan::from_json("{} trailing").is_err());
}

#[test]
fn accepts_valid_borrowed_reuse_stack_and_arena_plans() {
    // Borrowed params are read-only: Use/Read are legal.
    let borrowed_only = FnMemoryPlan {
        param_modes: vec![ParamMode::Borrowed],
        ..Default::default()
    };
    assert_eq!(
        verify_fn_memory_plan(
            1,
            &[MemoryOp::Use { local: 0 }, MemoryOp::Read { local: 0 }],
            &borrowed_only
        ),
        Ok(())
    );

    // Combined valid plan: borrowed read, Perceus reuse on last use, non-escaping stack/arena.
    let plan = FnMemoryPlan {
        param_modes: vec![ParamMode::Borrowed, ParamMode::Owned],
        alloc_modes: BTreeMap::from([
            (2, AllocMode::Stack),
            (3, AllocMode::Arena { region_id: 9 }),
            (4, AllocMode::Reuse { source_local: 1 }),
        ]),
        unbox_return: Some(true),
        drop_points: BTreeMap::from([(2, 5), (3, 7)]),
    };
    let ops = vec![
        MemoryOp::Alloc { local: 2 },   // stmt 0: stack alloc
        MemoryOp::Alloc { local: 3 },   // stmt 1: scoped arena alloc
        MemoryOp::Use { local: 0 },     // stmt 2: borrowed read
        MemoryOp::Read { local: 0 },    // stmt 3: borrowed read alias
        MemoryOp::Use { local: 1 },     // stmt 4: last use of owned reuse source
        MemoryOp::Use { local: 2 },     // stmt 5: stack use, dropped after stmt 5
        MemoryOp::Alloc { local: 4 },   // stmt 6: Perceus reuse of local 1
        MemoryOp::Use { local: 3 },     // stmt 7: arena use, dropped after stmt 7
        MemoryOp::Return { local: 4 },  // stmt 8: returned reused heap cell
    ];
    assert_eq!(verify_fn_memory_plan(2, &ops, &plan), Ok(()));
}

#[test]
fn rejects_invalid_borrow_and_reuse_plans() {
    // Parameter count mismatch when param_modes is non-empty.
    let mismatch = FnMemoryPlan {
        param_modes: vec![ParamMode::Owned],
        ..Default::default()
    };
    assert!(verify_fn_memory_plan(2, &[], &mismatch).is_err());

    // Escaping borrowed param via return.
    let borrowed = FnMemoryPlan {
        param_modes: vec![ParamMode::Borrowed],
        ..Default::default()
    };
    assert!(verify_fn_memory_plan(1, &[MemoryOp::Return { local: 0 }], &borrowed).is_err());

    // Borrowed param cannot be moved or dropped.
    assert!(
        verify_fn_memory_plan(
            1,
            &[MemoryOp::Move { src: 0, dst: 1 }],
            &borrowed
        )
        .is_err()
    );
    assert!(verify_fn_memory_plan(1, &[MemoryOp::Drop { local: 0 }], &borrowed).is_err());

    // Borrowed param cannot be captured into an escaping heap/global object.
    let heap_target = FnMemoryPlan {
        param_modes: vec![ParamMode::Borrowed, ParamMode::Owned],
        alloc_modes: BTreeMap::from([(1, AllocMode::Heap)]),
        ..Default::default()
    };
    assert!(
        verify_fn_memory_plan(
            2,
            &[
                MemoryOp::Alloc { local: 1 },
                MemoryOp::StoreRef { target: 1, val: 0 },
            ],
            &heap_target
        )
        .is_err()
    );

    // Drop point targeting borrowed param is rejected.
    let borrowed_drop_point = FnMemoryPlan {
        param_modes: vec![ParamMode::Borrowed],
        drop_points: BTreeMap::from([(0, 0)]),
        ..Default::default()
    };
    assert!(
        verify_fn_memory_plan(1, &[MemoryOp::Use { local: 0 }], &borrowed_drop_point).is_err()
    );

    // Reusing a borrowed param as source_local is rejected.
    let reuse_borrowed = FnMemoryPlan {
        param_modes: vec![ParamMode::Borrowed],
        alloc_modes: BTreeMap::from([(1, AllocMode::Reuse { source_local: 0 })]),
        ..Default::default()
    };
    assert!(verify_fn_memory_plan(1, &[MemoryOp::Alloc { local: 1 }], &reuse_borrowed).is_err());

    // Use-after-Reuse: source local used again after the reuse site.
    let reuse_owned = FnMemoryPlan {
        param_modes: vec![ParamMode::Owned],
        alloc_modes: BTreeMap::from([(1, AllocMode::Reuse { source_local: 0 })]),
        ..Default::default()
    };
    assert!(
        verify_fn_memory_plan(
            1,
            &[MemoryOp::Alloc { local: 1 }, MemoryOp::Use { local: 0 }],
            &reuse_owned
        )
        .is_err()
    );

    // Double-Reuse: two allocations reuse the same source local.
    let double_reuse = FnMemoryPlan {
        param_modes: vec![ParamMode::Owned],
        alloc_modes: BTreeMap::from([
            (1, AllocMode::Reuse { source_local: 0 }),
            (2, AllocMode::Reuse { source_local: 0 }),
        ]),
        ..Default::default()
    };
    assert!(
        verify_fn_memory_plan(
            1,
            &[MemoryOp::Alloc { local: 1 }, MemoryOp::Alloc { local: 2 }],
            &double_reuse
        )
        .is_err()
    );

    // Reuse source also scheduled for a drop point => reuse+drop invalid.
    let reuse_then_drop = FnMemoryPlan {
        param_modes: vec![ParamMode::Owned],
        alloc_modes: BTreeMap::from([(1, AllocMode::Reuse { source_local: 0 })]),
        drop_points: BTreeMap::from([(0, 0)]),
        ..Default::default()
    };
    assert!(
        verify_fn_memory_plan(
            1,
            &[MemoryOp::Alloc { local: 1 }, MemoryOp::Return { local: 1 }],
            &reuse_then_drop
        )
        .is_err()
    );
}

#[test]
fn rejects_stack_and_arena_escapes() {
    // Stack return escape.
    let stack = FnMemoryPlan {
        alloc_modes: BTreeMap::from([(0, AllocMode::Stack)]),
        ..Default::default()
    };
    assert!(
        verify_fn_memory_plan(
            0,
            &[MemoryOp::Alloc { local: 0 }, MemoryOp::Return { local: 0 }],
            &stack
        )
        .is_err()
    );

    // Arena return escape.
    let arena = FnMemoryPlan {
        alloc_modes: BTreeMap::from([(0, AllocMode::Arena { region_id: 3 })]),
        ..Default::default()
    };
    assert!(
        verify_fn_memory_plan(
            0,
            &[MemoryOp::Alloc { local: 0 }, MemoryOp::Return { local: 0 }],
            &arena
        )
        .is_err()
    );

    // Stack / arena captured into escaping heap container.
    let escape_targets = FnMemoryPlan {
        alloc_modes: BTreeMap::from([
            (0, AllocMode::Heap),
            (1, AllocMode::Stack),
            (2, AllocMode::Arena { region_id: 4 }),
        ]),
        ..Default::default()
    };
    assert!(
        verify_fn_memory_plan(
            0,
            &[
                MemoryOp::Alloc { local: 0 },
                MemoryOp::Alloc { local: 1 },
                MemoryOp::StoreRef { target: 0, val: 1 },
            ],
            &escape_targets
        )
        .is_err()
    );
    assert!(
        verify_fn_memory_plan(
            0,
            &[
                MemoryOp::Alloc { local: 0 },
                MemoryOp::Alloc { local: 2 },
                MemoryOp::Store { target: 0, value: 2 },
            ],
            &escape_targets
        )
        .is_err()
    );
}

#[test]
fn rejects_use_after_drop_and_double_drop() {
    let heap = FnMemoryPlan {
        alloc_modes: BTreeMap::from([(0, AllocMode::Heap)]),
        ..Default::default()
    };

    // Explicit Drop followed by Use => use-after-drop.
    assert!(
        verify_fn_memory_plan(
            0,
            &[
                MemoryOp::Alloc { local: 0 },
                MemoryOp::Drop { local: 0 },
                MemoryOp::Use { local: 0 },
            ],
            &heap
        )
        .is_err()
    );

    // Drop point at stmt 0 drops after Alloc, so Use at stmt 1 is after drop.
    let early_drop_point = FnMemoryPlan {
        alloc_modes: BTreeMap::from([(0, AllocMode::Heap)]),
        drop_points: BTreeMap::from([(0, 0)]),
        ..Default::default()
    };
    assert!(
        verify_fn_memory_plan(
            0,
            &[MemoryOp::Alloc { local: 0 }, MemoryOp::Use { local: 0 }],
            &early_drop_point
        )
        .is_err()
    );

    // Double explicit Drop.
    assert!(
        verify_fn_memory_plan(
            0,
            &[
                MemoryOp::Alloc { local: 0 },
                MemoryOp::Drop { local: 0 },
                MemoryOp::Drop { local: 0 },
            ],
            &heap
        )
        .is_err()
    );

    // Explicit Drop plus drop point on the same local => double-drop.
    assert!(
        verify_fn_memory_plan(
            0,
            &[MemoryOp::Alloc { local: 0 }, MemoryOp::Drop { local: 0 }],
            &early_drop_point
        )
        .is_err()
    );

    // Valid: drop point after last use.
    let late_drop_point = FnMemoryPlan {
        alloc_modes: BTreeMap::from([(0, AllocMode::Heap)]),
        drop_points: BTreeMap::from([(0, 1)]),
        ..Default::default()
    };
    assert_eq!(
        verify_fn_memory_plan(
            0,
            &[MemoryOp::Alloc { local: 0 }, MemoryOp::Use { local: 0 }],
            &late_drop_point
        ),
        Ok(())
    );
}
