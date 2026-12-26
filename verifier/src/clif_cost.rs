//! Exact Cranelift 0.139 x86-64 cost oracle directly over `Milo-Core v4` ASTs.
//!
//! Mirrors Milo's `superopt/src/clif.rs` lowering and cycle table 1-to-1 (including
//! `--trap-overflow` checks for `Add`/`Sub`/`Mul`/`Neg`/`Abs`/`Div`/`Rem`, heap `cell`
//! allocations for `Pair`/`Some`, and Cranelift `opt_level=speed` mid-end optimization),
//! so `verifier` measures TRUE native machine-code cost (`clif_cycles`, `clif_ops`,
//! `native_bytes`, `clif_cells`, `clif_branches`) instead of Interaction Net steps.

use core_lang::{check_closed, Expr, Type};
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, AbiParam, BlockArg, ExtFuncData, ExternalName, FuncRef, InstBuilder, MemFlagsData,
    Opcode, Signature, TrapCode, Type as ClifType, UserExternalName, UserFuncName, Value,
};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

const I64: ClifType = types::I64;
const I8: ClifType = types::I8;
const I64X2: ClifType = types::I64X2;

/// Real Cranelift 0.139 compiled cost metrics for a single `Milo-Core v4` expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClifCost {
    /// Post-optimization Cranelift cycle count (exact table from Milo's `clif.rs`).
    pub clif_cycles: u32,
    /// Post-optimization Cranelift IR instruction count.
    pub clif_ops: u32,
    /// Compiled native machine-code length in bytes.
    pub native_bytes: u32,
    /// Number of heap `cell` allocations (`Pair`/`Some`).
    pub clif_cells: u32,
    /// Number of conditional branch (`brif`) instructions remaining after optimization.
    pub clif_branches: u32,
}

impl ClifCost {
    /// Combined latency-weighted score used for tie-breaking when preferring branchless code.
    pub fn weighted_score(self) -> u32 {
        self.clif_cycles + self.clif_branches * 2
    }
}

fn host_isa() -> Result<&'static Arc<dyn TargetIsa>, String> {
    static ISA: OnceLock<Result<Arc<dyn TargetIsa>, String>> = OnceLock::new();
    ISA.get_or_init(|| {
        let mut flag_builder = settings::builder();
        flag_builder
            .set("opt_level", "speed")
            .map_err(|e| format!("opt_level: {e}"))?;
        let isa_builder =
            cranelift_native::builder().map_err(|e| format!("host isa builder: {e}"))?;
        isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| format!("host isa finish: {e}"))
    })
    .as_ref()
    .map_err(|e| e.clone())
}

#[derive(Clone)]
enum LowerVal {
    Val(Value),
    /// Statically known inline lambda (for let-bindings / higher-order args inside an AST).
    Closure {
        body: Box<Expr>,
        captured_env: Vec<LowerVal>,
    },
}

struct Lower<'a> {
    b: FunctionBuilder<'a>,
    cell_fn: FuncRef,
    trap_overflow: bool,
    cells: u32,
}

impl Lower<'_> {
    fn trap(&mut self, when: Value) {
        self.b.ins().trapnz(when, TrapCode::INTEGER_OVERFLOW);
    }

    fn ty(&self, v: Value) -> ClifType {
        self.b.func.dfg.value_type(v)
    }

    fn as_i64(&mut self, v: Value) -> Value {
        match self.ty(v) {
            I64 => v,
            I8 => self.b.ins().uextend(I64, v),
            I64X2 => self.b.ins().extractlane(v, 0),
            _ => v,
        }
    }

    fn as_i8(&mut self, v: Value) -> Value {
        match self.ty(v) {
            I8 => v,
            I64 => self.b.ins().ireduce(I8, v),
            _ => self.b.ins().iconst(I8, 0),
        }
    }

    fn make_cell(&mut self, tag: i64, parts: &[Value]) -> Value {
        self.cells += 1;
        let size = self.b.ins().iconst(I64, 8 * (parts.len() as i64 + 1));
        let call = self.b.ins().call(self.cell_fn, &[size]);
        let ptr = self.b.inst_results(call)[0];
        let tag_v = self.b.ins().iconst(I64, tag);
        self.b.ins().store(MemFlagsData::trusted(), tag_v, ptr, 0);
        for (i, &p) in parts.iter().enumerate() {
            let w = self.as_i64(p);
            self.b
                .ins()
                .store(MemFlagsData::trusted(), w, ptr, 8 * (i as i32 + 1));
        }
        ptr
    }

    fn load_part(&mut self, ptr: Value, idx: usize) -> Value {
        let p = self.as_i64(ptr);
        self.b
            .ins()
            .load(I64, MemFlagsData::trusted(), p, 8 * (idx as i32 + 1))
    }

    fn expect_val(&mut self, lv: LowerVal) -> Result<Value, String> {
        match lv {
            LowerVal::Val(v) => Ok(v),
            LowerVal::Closure { .. } => Err("higher-order closure escaped to value position".into()),
        }
    }

    fn eval_val(&mut self, expr: &Expr, env: &[LowerVal]) -> Result<Value, String> {
        let lv = self.eval(expr, env)?;
        self.expect_val(lv)
    }

    fn eval(&mut self, expr: &Expr, env: &[LowerVal]) -> Result<LowerVal, String> {
        match expr {
            Expr::Int(n) => Ok(LowerVal::Val(self.b.ins().iconst(I64, *n))),
            Expr::Bool(b) => Ok(LowerVal::Val(self.b.ins().iconst(I8, i64::from(*b)))),
            Expr::Var(idx) => {
                let pos = env
                    .len()
                    .checked_sub(1 + (*idx as usize))
                    .ok_or_else(|| format!("unbound var #{idx}"))?;
                Ok(env[pos].clone())
            }
            Expr::Lam(_, body) => Ok(LowerVal::Closure {
                body: body.clone(),
                captured_env: env.to_vec(),
            }),
            Expr::App(f, arg) => {
                // Fast path: `(lam x. body) arg` -> direct SSA let-binding (zero call overhead!)
                let arg_lv = self.eval(arg, env)?;
                let f_lv = self.eval(f, env)?;
                match f_lv {
                    LowerVal::Closure {
                        body,
                        mut captured_env,
                    } => {
                        captured_env.push(arg_lv);
                        self.eval(&body, &captured_env)
                    }
                    LowerVal::Val(_) => {
                        // Opaque higher-order parameter call: model as a real indirect call cost
                        let a_val = self.expect_val(arg_lv)?;
                        let a_w = self.as_i64(a_val);
                        let call = self.b.ins().call(self.cell_fn, &[a_w]);
                        Ok(LowerVal::Val(self.b.inst_results(call)[0]))
                    }
                }
            }
            Expr::Neg(a) => {
                let v = self.eval_val(a, env)?;
                let v = self.as_i64(v);
                if self.trap_overflow {
                    let zero = self.b.ins().iconst(I64, 0);
                    let (res, ovf) = self.b.ins().ssub_overflow(zero, v);
                    self.trap(ovf);
                    Ok(LowerVal::Val(res))
                } else {
                    Ok(LowerVal::Val(self.b.ins().ineg(v)))
                }
            }
            Expr::Abs(a) => {
                let v = self.eval_val(a, env)?;
                let v = self.as_i64(v);
                let res = self.b.ins().iabs(v);
                if self.trap_overflow {
                    let zero = self.b.ins().iconst(I64, 0);
                    let ovf = self.b.ins().icmp(IntCC::SignedLessThan, res, zero);
                    self.trap(ovf);
                }
                Ok(LowerVal::Val(res))
            }
            Expr::Not(a) => {
                let v = self.eval_val(a, env)?;
                let v = self.as_i8(v);
                Ok(LowerVal::Val(self.b.ins().bxor_imm_s(v, 1)))
            }
            Expr::Add(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                if self.trap_overflow {
                    let (res, ovf) = self.b.ins().sadd_overflow(va, vb);
                    self.trap(ovf);
                    Ok(LowerVal::Val(res))
                } else {
                    Ok(LowerVal::Val(self.b.ins().iadd(va, vb)))
                }
            }
            Expr::Sub(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                if self.trap_overflow {
                    let (res, ovf) = self.b.ins().ssub_overflow(va, vb);
                    self.trap(ovf);
                    Ok(LowerVal::Val(res))
                } else {
                    Ok(LowerVal::Val(self.b.ins().isub(va, vb)))
                }
            }
            Expr::Mul(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                if self.trap_overflow {
                    let (res, ovf) = self.b.ins().smul_overflow(va, vb);
                    self.trap(ovf);
                    Ok(LowerVal::Val(res))
                } else {
                    Ok(LowerVal::Val(self.b.ins().imul(va, vb)))
                }
            }
            Expr::Div(a, b) | Expr::Rem(a, b) => {
                let is_div = matches!(expr, Expr::Div(_, _));
                let const_rhs = match b.as_ref() {
                    Expr::Int(n) => Some(*n),
                    _ => None,
                };
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                // Exact mirror of Milo's `clif.rs`: trap on b == 0 or b == -1 unless safe constant
                if const_rhs.is_none_or(|n| n == 0 || n == -1) {
                    let more = self.b.ins().iadd_imm_s(vb, 1);
                    let bad = self
                        .b
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, more, 1);
                    self.trap(bad);
                }
                let res = if is_div {
                    self.b.ins().sdiv(va, vb)
                } else {
                    self.b.ins().srem(va, vb)
                };
                Ok(LowerVal::Val(res))
            }
            Expr::BitAnd(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                Ok(LowerVal::Val(self.b.ins().band(va, vb)))
            }
            Expr::BitOr(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                Ok(LowerVal::Val(self.b.ins().bor(va, vb)))
            }
            Expr::BitXor(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                Ok(LowerVal::Val(self.b.ins().bxor(va, vb)))
            }
            Expr::Shl(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                Ok(LowerVal::Val(self.b.ins().ishl(va, vb)))
            }
            Expr::Shr(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                Ok(LowerVal::Val(self.b.ins().sshr(va, vb)))
            }
            Expr::Min(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                Ok(LowerVal::Val(self.b.ins().smin(va, vb)))
            }
            Expr::Max(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                Ok(LowerVal::Val(self.b.ins().smax(va, vb)))
            }
            Expr::Eq(a, b) | Expr::Ne(a, b) | Expr::Lt(a, b) | Expr::Le(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                let cc = match expr {
                    Expr::Eq(_, _) => IntCC::Equal,
                    Expr::Ne(_, _) => IntCC::NotEqual,
                    Expr::Lt(_, _) => IntCC::SignedLessThan,
                    Expr::Le(_, _) => IntCC::SignedLessThanOrEqual,
                    _ => unreachable!(),
                };
                Ok(LowerVal::Val(self.b.ins().icmp(cc, va, vb)))
            }
            Expr::If(c, t, e) => {
                let vc = self.eval_val(c, env)?;
                let vc = self.as_i8(vc);
                let then_blk = self.b.create_block();
                let else_blk = self.b.create_block();
                let merge_blk = self.b.create_block();
                self.b.ins().brif(vc, then_blk, &[], else_blk, &[]);

                self.b.switch_to_block(then_blk);
                let vt = self.eval_val(t, env)?;
                let res_ty = self.ty(vt);
                let merge_param = self.b.append_block_param(merge_blk, res_ty);
                self.b.ins().jump(merge_blk, &[BlockArg::Value(vt)]);

                self.b.switch_to_block(else_blk);
                let mut ve = self.eval_val(e, env)?;
                if self.ty(ve) != res_ty {
                    ve = match res_ty {
                        I64 => self.as_i64(ve),
                        I8 => self.as_i8(ve),
                        _ => ve,
                    };
                }
                self.b.ins().jump(merge_blk, &[BlockArg::Value(ve)]);

                self.b.switch_to_block(merge_blk);
                Ok(LowerVal::Val(merge_param))
            }
            Expr::Pair(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                Ok(LowerVal::Val(self.make_cell(0, &[va, vb])))
            }
            Expr::Fst(p) => {
                let vp = self.eval_val(p, env)?;
                Ok(LowerVal::Val(self.load_part(vp, 0)))
            }
            Expr::Snd(p) => {
                let vp = self.eval_val(p, env)?;
                Ok(LowerVal::Val(self.load_part(vp, 1)))
            }
            Expr::None(_) => Ok(LowerVal::Val(self.b.ins().iconst(I64, 0))),
            Expr::Some(a) => {
                let va = self.eval_val(a, env)?;
                Ok(LowerVal::Val(self.make_cell(2, &[va])))
            }
            Expr::MatchOpt(scrut, none_arm, some_fn) => {
                let vs = self.eval_val(scrut, env)?;
                let vs = self.as_i64(vs);
                let is_none = self.b.ins().icmp_imm_s(IntCC::Equal, vs, 0);
                let none_blk = self.b.create_block();
                let some_blk = self.b.create_block();
                let merge_blk = self.b.create_block();
                self.b.ins().brif(is_none, none_blk, &[], some_blk, &[]);

                self.b.switch_to_block(none_blk);
                let vn = self.eval_val(none_arm, env)?;
                let res_ty = self.ty(vn);
                let merge_param = self.b.append_block_param(merge_blk, res_ty);
                self.b.ins().jump(merge_blk, &[BlockArg::Value(vn)]);

                self.b.switch_to_block(some_blk);
                let inner = self.load_part(vs, 0);
                let sf = self.eval(some_fn, env)?;
                let mut vm = match sf {
                    LowerVal::Closure {
                        body,
                        mut captured_env,
                    } => {
                        captured_env.push(LowerVal::Val(inner));
                        self.eval_val(&body, &captured_env)?
                    }
                    LowerVal::Val(_) => {
                        let call = self.b.ins().call(self.cell_fn, &[inner]);
                        self.b.inst_results(call)[0]
                    }
                };
                if self.ty(vm) != res_ty {
                    vm = match res_ty {
                        I64 => self.as_i64(vm),
                        I8 => self.as_i8(vm),
                        _ => vm,
                    };
                }
                self.b.ins().jump(merge_blk, &[BlockArg::Value(vm)]);

                self.b.switch_to_block(merge_blk);
                Ok(LowerVal::Val(merge_param))
            }
            Expr::VPack(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let (va, vb) = (self.as_i64(va), self.as_i64(vb));
                let v0 = self.b.ins().splat(I64X2, va);
                let v1 = self.b.ins().insertlane(v0, vb, 1);
                Ok(LowerVal::Val(v1))
            }
            Expr::VSplat(a) => {
                let va = self.eval_val(a, env)?;
                let va = self.as_i64(va);
                Ok(LowerVal::Val(self.b.ins().splat(I64X2, va)))
            }
            Expr::VAdd(a, b) | Expr::VSub(a, b) | Expr::VMul(a, b) | Expr::VMin(a, b) | Expr::VMax(a, b) => {
                let va = self.eval_val(a, env)?;
                let vb = self.eval_val(b, env)?;
                let res = match expr {
                    Expr::VAdd(_, _) => self.b.ins().iadd(va, vb),
                    Expr::VSub(_, _) => self.b.ins().isub(va, vb),
                    Expr::VMul(_, _) => self.b.ins().imul(va, vb),
                    Expr::VMin(_, _) => self.b.ins().smin(va, vb),
                    Expr::VMax(_, _) => self.b.ins().smax(va, vb),
                    _ => unreachable!(),
                };
                Ok(LowerVal::Val(res))
            }
            Expr::VExt0(a) => {
                let va = self.eval_val(a, env)?;
                Ok(LowerVal::Val(self.b.ins().extractlane(va, 0)))
            }
            Expr::VExt1(a) => {
                let va = self.eval_val(a, env)?;
                Ok(LowerVal::Val(self.b.ins().extractlane(va, 1)))
            }
        }
    }
}

fn clif_type_for(ty: &Type) -> ClifType {
    match ty {
        Type::Bool => I8,
        Type::Vec2 => I64X2,
        _ => I64,
    }
}

/// Compile `expr` through Cranelift 0.139 (`opt_level=speed`) and return exact native cost metrics.
pub fn compile_clif_cost(expr: &Expr, trap_overflow: bool) -> Result<ClifCost, String> {
    let ty = check_closed(expr).map_err(|e| format!("type check: {e}"))?;
    let (arg_tys, ret_ty) = ty.split_arrows();
    let isa = host_isa()?;

    let mut body = expr;
    let mut peeled = 0usize;
    while let Expr::Lam(_, inner) = body {
        if peeled >= arg_tys.len() {
            break;
        }
        body = inner;
        peeled += 1;
    }

    let mut ctx = Context::new();
    ctx.func.signature = Signature::new(CallConv::SystemV);
    ctx.func.name = UserFuncName::user(0, 0);
    for a in &arg_tys {
        ctx.func.signature.params.push(AbiParam::new(clif_type_for(a)));
    }
    ctx.func
        .signature
        .returns
        .push(AbiParam::new(clif_type_for(&ret_ty)));

    // External helper stub for heap cell allocations (`fn cell(size: i64) -> *mut i64`)
    let mut cell_sig = Signature::new(CallConv::SystemV);
    cell_sig.params.push(AbiParam::new(I64));
    cell_sig.returns.push(AbiParam::new(I64));
    let cell_sig_ref = ctx.func.import_signature(cell_sig);
    let cell_ext = ctx
        .func
        .declare_imported_user_function(UserExternalName::new(0, 1));
    let cell_fn = ctx.func.import_function(ExtFuncData {
        name: ExternalName::user(cell_ext),
        signature: cell_sig_ref,
        colocated: false,
        patchable: false,
    });

    let mut fbc = FunctionBuilderContext::new();
    let cells;
    {
        let mut l = Lower {
            b: FunctionBuilder::new(&mut ctx.func, &mut fbc),
            cell_fn,
            trap_overflow,
            cells: 0,
        };
        let entry = l.b.create_block();
        l.b.append_block_params_for_function_params(entry);
        l.b.switch_to_block(entry);
        let env: Vec<LowerVal> = l
            .b
            .block_params(entry)
            .iter()
            .copied()
            .map(LowerVal::Val)
            .collect();
        let ret_val = l.eval_val(body, &env)?;
        let expected_ret = clif_type_for(&ret_ty);
        let ret_val = if l.ty(ret_val) != expected_ret {
            match expected_ret {
                I64 => l.as_i64(ret_val),
                I8 => l.as_i8(ret_val),
                _ => ret_val,
            }
        } else {
            ret_val
        };
        l.b.ins().return_(&[ret_val]);
        l.b.seal_all_blocks();
        cells = l.cells;
        l.b.finalize(isa.frontend_config());
    }

    let native_bytes = ctx
        .compile(isa.as_ref(), &mut ControlPlane::default())
        .map_err(|e| format!("cranelift compile: {e:?}"))?
        .code_buffer()
        .len() as u32;

    let mut clif_ops: u32 = 0;
    let mut clif_cycles: u32 = 0;
    let mut clif_branches: u32 = 0;
    for blk in ctx.func.layout.blocks() {
        for inst in ctx.func.layout.block_insts(blk) {
            clif_ops += 1;
            let op = ctx.func.dfg.insts[inst].opcode();
            if op == Opcode::Brif {
                clif_branches += 1;
            }
            // Exact cycle table from Milo's `superopt/src/clif.rs`
            clif_cycles += match op {
                Opcode::Iconst | Opcode::Jump | Opcode::Return => 0,
                Opcode::Sdiv | Opcode::Srem | Opcode::Udiv | Opcode::Urem => 14,
                Opcode::Imul | Opcode::Umulhi | Opcode::Smulhi | Opcode::SmulOverflow => 3,
                Opcode::Load => 4,
                Opcode::Call => 20,
                _ => 1,
            };
        }
    }
    Ok(ClifCost {
        clif_cycles,
        clif_ops,
        native_bytes,
        clif_cells: cells,
        clif_branches,
    })
}
