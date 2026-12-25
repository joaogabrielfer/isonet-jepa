use crate::ast::{Expr, Type, INT_LITERALS, INT_LITERALS_V4, MAX_VAR};
use crate::tokens::{detokenize, tokenize_type, Token, TokenizeError, VOCAB_SIZE};
use crate::typecheck::{check_closed, TypeError};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum MaskError {
    #[error("token {token:?} is masked out in the current decoder state")]
    InvalidToken { token: Token },
    #[error("decoder is not complete yet (remaining stack tasks: {remaining})")]
    Incomplete { remaining: usize },
    #[error("detokenization failed: {0}")]
    Tokenize(#[from] TokenizeError),
    #[error("type check failed on finished AST: {0}")]
    TypeCheck(#[from] TypeError),
}

#[derive(Clone, Debug)]
enum Task {
    ExpectExpr { expected: Type, depth_left: usize },
    ExpectExactToken(Token),
    ExpectFreeType { type_depth_left: usize, allow_arrow: bool },
    CombineArrow,
    CombinePair,
    CombineOption,
    FinishApp { ret_ty: Type, child_depth: usize },
    FinishFst { fst_ty: Type, child_depth: usize },
    FinishSnd { snd_ty: Type, child_depth: usize },
    FinishMatchOpt { ret_ty: Type, child_depth: usize },
    PopEnv,
}

/// Top-down type-masked decoding state machine for Milo-Core v3 prefix AST token streams.
#[derive(Clone, Debug)]
pub struct TypeMaskDecoder {
    target_type: Type,
    max_type_depth: usize,
    env: Vec<Type>,
    tasks: Vec<Task>,
    completed_types: Vec<Type>,
    tokens: Vec<Token>,
    finished_with_eos: bool,
}

impl TypeMaskDecoder {
    pub fn new(target_type: Type, max_expr_depth: usize, max_type_depth: usize) -> Self {
        let tasks = vec![Task::ExpectExpr {
            expected: target_type.clone(),
            depth_left: max_expr_depth,
        }];
        Self {
            target_type,
            max_type_depth,
            env: Vec::new(),
            tasks,
            completed_types: Vec::new(),
            tokens: Vec::new(),
            finished_with_eos: false,
        }
    }

    pub fn is_done(&self) -> bool {
        self.tasks.is_empty()
    }

    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }

    pub fn env(&self) -> &[Type] {
        &self.env
    }

    pub fn valid_mask(&self) -> [bool; VOCAB_SIZE] {
        let mut mask = [false; VOCAB_SIZE];
        let Some(top) = self.tasks.last() else {
            mask[Token::Eos.to_id() as usize] = true;
            return mask;
        };

        match top {
            Task::ExpectExactToken(tok) => {
                mask[tok.to_id() as usize] = true;
            }
            Task::ExpectFreeType {
                type_depth_left,
                allow_arrow,
            } => {
                mask[Token::TInt.to_id() as usize] = true;
                mask[Token::TBool.to_id() as usize] = true;
                mask[Token::TVec2.to_id() as usize] = true;
                if *type_depth_left > 0 {
                    mask[Token::TPair.to_id() as usize] = true;
                    mask[Token::TOption.to_id() as usize] = true;
                    if *allow_arrow {
                        mask[Token::TArrow.to_id() as usize] = true;
                    }
                }
            }
            Task::ExpectExpr {
                expected,
                depth_left,
            } => {
                // Matching variables in scope
                for (db_idx, ty) in self.env.iter().rev().enumerate() {
                    if db_idx < MAX_VAR && ty == expected {
                        mask[Token::Var(db_idx as u8).to_id() as usize] = true;
                    }
                }

                // Type-specific introduction/computation forms
                match expected {
                    Type::Int => {
                        for &n in &INT_LITERALS {
                            mask[Token::Int(n).to_id() as usize] = true;
                        }
                        for &n in &INT_LITERALS_V4 {
                            mask[Token::Int(n).to_id() as usize] = true;
                        }
                        if *depth_left > 0 {
                            for tok in [
                                Token::Add,
                                Token::Sub,
                                Token::Mul,
                                Token::Div,
                                Token::Rem,
                                Token::Neg,
                                Token::Abs,
                                Token::BitAnd,
                                Token::BitOr,
                                Token::BitXor,
                                Token::Shl,
                                Token::Shr,
                                Token::Min,
                                Token::Max,
                                Token::VExt0,
                                Token::VExt1,
                            ] {
                                mask[tok.to_id() as usize] = true;
                            }
                        }
                    }
                    Type::Bool => {
                        mask[Token::BoolFalse.to_id() as usize] = true;
                        mask[Token::BoolTrue.to_id() as usize] = true;
                        if *depth_left > 0 {
                            for tok in [Token::Eq, Token::Ne, Token::Lt, Token::Le, Token::Not] {
                                mask[tok.to_id() as usize] = true;
                            }
                        }
                    }
                    Type::Vec2 => {
                        // VSplat always allowed (strictly shrinks Vec2 -> Int)
                        mask[Token::VSplat.to_id() as usize] = true;
                        if *depth_left > 0 {
                            for tok in [
                                Token::VPack,
                                Token::VAdd,
                                Token::VSub,
                                Token::VMul,
                                Token::VMin,
                                Token::VMax,
                            ] {
                                mask[tok.to_id() as usize] = true;
                            }
                        }
                    }
                    Type::Pair(_, _) => {
                        // Pair always allowed (strictly shrinks Pair(A, B) -> A, B)
                        mask[Token::Pair.to_id() as usize] = true;
                    }
                    Type::Option(_) => {
                        // None always allowed (strictly shrinks Option(T) -> type tokens of T)
                        mask[Token::None.to_id() as usize] = true;
                        if *depth_left > 0 {
                            mask[Token::Some.to_id() as usize] = true;
                        }
                    }
                    Type::Arrow(_, _) => {
                        if self.env.len() < MAX_VAR {
                            mask[Token::Lam.to_id() as usize] = true;
                        }
                    }
                }

                // Polymorphic elimination/branch forms (require depth budget > 0)
                if *depth_left > 0 {
                    mask[Token::If.to_id() as usize] = true;
                    mask[Token::Fst.to_id() as usize] = true;
                    mask[Token::Snd.to_id() as usize] = true;

                    let min_binders = arrow_chain_len(expected);
                    if self.env.len() + 1 + min_binders < MAX_VAR {
                        mask[Token::App.to_id() as usize] = true;
                        mask[Token::MatchOpt.to_id() as usize] = true;
                    }
                }
            }
            _ => unreachable!("internal tasks must be drained before querying valid_mask"),
        }

        mask
    }

    pub fn valid_tokens(&self) -> Vec<Token> {
        let mask = self.valid_mask();
        (0..VOCAB_SIZE as u8)
            .filter(|&id| mask[id as usize])
            .filter_map(Token::from_id)
            .collect()
    }

    pub fn step(&mut self, token: Token) -> Result<(), MaskError> {
        let mask = self.valid_mask();
        if !mask[token.to_id() as usize] {
            return Err(MaskError::InvalidToken { token });
        }

        if self.tasks.is_empty() {
            self.finished_with_eos = true;
            return Ok(());
        }

        self.tokens.push(token);
        let top = self.tasks.pop().expect("non-empty checked above");

        match top {
            Task::ExpectExactToken(_) => {}
            Task::ExpectFreeType {
                type_depth_left,
                allow_arrow,
            } => match token {
                Token::TInt => self.completed_types.push(Type::Int),
                Token::TBool => self.completed_types.push(Type::Bool),
                Token::TVec2 => self.completed_types.push(Type::Vec2),
                Token::TOption => {
                    let nd = type_depth_left - 1;
                    self.tasks.push(Task::CombineOption);
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: nd,
                        allow_arrow,
                    });
                }
                Token::TPair => {
                    let nd = type_depth_left - 1;
                    self.tasks.push(Task::CombinePair);
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: nd,
                        allow_arrow,
                    });
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: nd,
                        allow_arrow,
                    });
                }
                Token::TArrow => {
                    let nd = type_depth_left - 1;
                    self.tasks.push(Task::CombineArrow);
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: nd,
                        allow_arrow,
                    });
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: nd,
                        allow_arrow,
                    });
                }
                _ => unreachable!("validated by mask"),
            },
            Task::ExpectExpr {
                expected,
                depth_left,
            } => match token {
                Token::Var(_) | Token::Int(_) | Token::BoolFalse | Token::BoolTrue => {}
                Token::Lam => {
                    let Type::Arrow(arg_ty, ret_ty) = expected else {
                        unreachable!();
                    };
                    self.env.push((*arg_ty).clone());
                    self.tasks.push(Task::PopEnv);
                    self.tasks.push(Task::ExpectExpr {
                        expected: *ret_ty,
                        depth_left: depth_left.saturating_sub(1),
                    });
                    push_exact_type_tokens(&mut self.tasks, &arg_ty);
                }
                Token::App => {
                    let rem = MAX_VAR.saturating_sub(self.env.len() + 1 + arrow_chain_len(&expected));
                    let td = self.max_type_depth.min(rem);
                    self.tasks.push(Task::FinishApp {
                        ret_ty: expected,
                        child_depth: depth_left - 1,
                    });
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: td,
                        allow_arrow: rem > 0,
                    });
                }
                Token::Add
                | Token::Sub
                | Token::Mul
                | Token::Div
                | Token::Rem
                | Token::BitAnd
                | Token::BitOr
                | Token::BitXor
                | Token::Shl
                | Token::Shr
                | Token::Min
                | Token::Max
                | Token::Eq
                | Token::Ne
                | Token::Lt
                | Token::Le
                | Token::VPack => {
                    let cd = depth_left - 1;
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Int,
                        depth_left: cd,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Int,
                        depth_left: cd,
                    });
                }
                Token::Neg | Token::Abs => {
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Int,
                        depth_left: depth_left - 1,
                    });
                }
                Token::VSplat => {
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Int,
                        depth_left: depth_left.saturating_sub(1),
                    });
                }
                Token::Not => {
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Bool,
                        depth_left: depth_left - 1,
                    });
                }
                Token::VAdd | Token::VSub | Token::VMul | Token::VMin | Token::VMax => {
                    let cd = depth_left - 1;
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Vec2,
                        depth_left: cd,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Vec2,
                        depth_left: cd,
                    });
                }
                Token::VExt0 | Token::VExt1 => {
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Vec2,
                        depth_left: depth_left - 1,
                    });
                }
                Token::If => {
                    let cd = depth_left - 1;
                    self.tasks.push(Task::ExpectExpr {
                        expected: expected.clone(),
                        depth_left: cd,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected,
                        depth_left: cd,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Bool,
                        depth_left: cd,
                    });
                }
                Token::Pair => {
                    let Type::Pair(a, b) = expected else {
                        unreachable!();
                    };
                    let cd = depth_left.saturating_sub(1);
                    self.tasks.push(Task::ExpectExpr {
                        expected: *b,
                        depth_left: cd,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: *a,
                        depth_left: cd,
                    });
                }
                Token::Fst => {
                    let rem = MAX_VAR.saturating_sub(self.env.len() + arrow_chain_len(&expected));
                    let td = self.max_type_depth.min(rem);
                    self.tasks.push(Task::FinishFst {
                        fst_ty: expected,
                        child_depth: depth_left - 1,
                    });
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: td,
                        allow_arrow: false,
                    });
                }
                Token::Snd => {
                    let rem = MAX_VAR.saturating_sub(self.env.len() + arrow_chain_len(&expected));
                    let td = self.max_type_depth.min(rem);
                    self.tasks.push(Task::FinishSnd {
                        snd_ty: expected,
                        child_depth: depth_left - 1,
                    });
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: td,
                        allow_arrow: false,
                    });
                }
                Token::None => {
                    let Type::Option(inner) = expected else {
                        unreachable!();
                    };
                    push_exact_type_tokens(&mut self.tasks, &inner);
                }
                Token::Some => {
                    let Type::Option(inner) = expected else {
                        unreachable!();
                    };
                    self.tasks.push(Task::ExpectExpr {
                        expected: *inner,
                        depth_left: depth_left - 1,
                    });
                }
                Token::MatchOpt => {
                    let rem = MAX_VAR.saturating_sub(self.env.len() + 1 + arrow_chain_len(&expected));
                    let td = self.max_type_depth.min(rem);
                    self.tasks.push(Task::FinishMatchOpt {
                        ret_ty: expected,
                        child_depth: depth_left - 1,
                    });
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: td,
                        allow_arrow: false,
                    });
                }
                _ => unreachable!("validated by mask"),
            },
            _ => unreachable!("internal tasks drained"),
        }

        self.drain_internal_tasks();
        Ok(())
    }

    fn drain_internal_tasks(&mut self) {
        while let Some(top) = self.tasks.last() {
            match top {
                Task::CombineArrow => {
                    self.tasks.pop();
                    let ret = self.completed_types.pop().expect("ret");
                    let arg = self.completed_types.pop().expect("arg");
                    self.completed_types.push(Type::arrow(arg, ret));
                }
                Task::CombinePair => {
                    self.tasks.pop();
                    let b = self.completed_types.pop().expect("pair b");
                    let a = self.completed_types.pop().expect("pair a");
                    self.completed_types.push(Type::pair(a, b));
                }
                Task::CombineOption => {
                    self.tasks.pop();
                    let t = self.completed_types.pop().expect("opt inner");
                    self.completed_types.push(Type::option(t));
                }
                Task::FinishApp { .. } => {
                    let Some(Task::FinishApp {
                        ret_ty,
                        child_depth,
                    }) = self.tasks.pop()
                    else {
                        unreachable!();
                    };
                    let arg_ty = self.completed_types.pop().expect("app arg_ty");
                    self.tasks.push(Task::ExpectExpr {
                        expected: arg_ty.clone(),
                        depth_left: child_depth,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::arrow(arg_ty, ret_ty),
                        depth_left: child_depth,
                    });
                }
                Task::FinishFst { .. } => {
                    let Some(Task::FinishFst {
                        fst_ty,
                        child_depth,
                    }) = self.tasks.pop()
                    else {
                        unreachable!();
                    };
                    let snd_ty = self.completed_types.pop().expect("fst snd_ty");
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::pair(fst_ty, snd_ty),
                        depth_left: child_depth,
                    });
                }
                Task::FinishSnd { .. } => {
                    let Some(Task::FinishSnd {
                        snd_ty,
                        child_depth,
                    }) = self.tasks.pop()
                    else {
                        unreachable!();
                    };
                    let fst_ty = self.completed_types.pop().expect("snd fst_ty");
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::pair(fst_ty, snd_ty),
                        depth_left: child_depth,
                    });
                }
                Task::FinishMatchOpt { .. } => {
                    let Some(Task::FinishMatchOpt {
                        ret_ty,
                        child_depth,
                    }) = self.tasks.pop()
                    else {
                        unreachable!();
                    };
                    let inner_ty = self.completed_types.pop().expect("match_opt inner_ty");
                    // Push in reverse parse order: opt, none_br, some_fn
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::arrow(inner_ty.clone(), ret_ty.clone()),
                        depth_left: child_depth,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: ret_ty,
                        depth_left: child_depth,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::option(inner_ty),
                        depth_left: child_depth,
                    });
                }
                Task::PopEnv => {
                    self.tasks.pop();
                    self.env.pop();
                }
                _ => break,
            }
        }
    }

    pub fn finish(self) -> Result<Expr, MaskError> {
        if !self.tasks.is_empty() {
            return Err(MaskError::Incomplete {
                remaining: self.tasks.len(),
            });
        }
        let expr = detokenize(&self.tokens)?;
        let ty = check_closed(&expr)?;
        debug_assert_eq!(ty, self.target_type);
        Ok(expr)
    }
}

fn push_exact_type_tokens(tasks: &mut Vec<Task>, ty: &Type) {
    let mut toks = Vec::new();
    tokenize_type(ty, &mut toks);
    for tok in toks.into_iter().rev() {
        tasks.push(Task::ExpectExactToken(tok));
    }
}

fn arrow_chain_len(mut ty: &Type) -> usize {
    let mut n = 0;
    while let Type::Arrow(_, ret) = ty {
        n += 1;
        ty = ret;
    }
    n
}
