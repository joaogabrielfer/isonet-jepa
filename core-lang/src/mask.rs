use crate::ast::{Expr, Type, INT_MAX, INT_MIN, MAX_VAR};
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
    ExpectFreeType { type_depth_left: usize },
    CombineArrow,
    FinishApp { ret_ty: Type, child_depth: usize },
    PopEnv,
}

/// Top-down type-masked decoding state machine for prefix AST token streams.
///
/// At every step, `valid_mask()` returns a boolean mask of length `VOCAB_SIZE`
/// containing only tokens guaranteed to lead to a finite, well-typed AST of
/// `target_type`.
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
    /// Create a decoder targeting a closed expression of `target_type`.
    ///
    /// - `max_expr_depth`: maximum nesting depth of non-terminal expression nodes (`App`, `If`, ops).
    /// - `max_type_depth`: maximum arrow depth for argument types introduced by `App`.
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

    /// True once a complete expression has been decoded (ready for `Eos` or `finish()`).
    pub fn is_done(&self) -> bool {
        self.tasks.is_empty()
    }

    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }

    pub fn env(&self) -> &[Type] {
        &self.env
    }

    /// Compute the exact boolean mask of valid next tokens (indexed by `Token::to_id()`).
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
            Task::ExpectFreeType { type_depth_left } => {
                mask[Token::TInt.to_id() as usize] = true;
                mask[Token::TBool.to_id() as usize] = true;
                if *type_depth_left > 0 {
                    mask[Token::TArrow.to_id() as usize] = true;
                }
            }
            Task::ExpectExpr {
                expected,
                depth_left,
            } => {
                // Variables in scope matching `expected`
                for (db_idx, ty) in self.env.iter().rev().enumerate() {
                    if db_idx < MAX_VAR && ty == expected {
                        mask[Token::Var(db_idx as u8).to_id() as usize] = true;
                    }
                }

                // Type-specific introduction forms
                match expected {
                    Type::Int => {
                        for n in INT_MIN..=INT_MAX {
                            mask[Token::Int(n).to_id() as usize] = true;
                        }
                        if *depth_left > 0 {
                            mask[Token::Add.to_id() as usize] = true;
                            mask[Token::Sub.to_id() as usize] = true;
                        }
                    }
                    Type::Bool => {
                        mask[Token::BoolFalse.to_id() as usize] = true;
                        mask[Token::BoolTrue.to_id() as usize] = true;
                        if *depth_left > 0 {
                            mask[Token::Eq.to_id() as usize] = true;
                            mask[Token::Lt.to_id() as usize] = true;
                        }
                    }
                    Type::Arrow(_, _) => {
                        // Always allow `Lam` when binder capacity permits, even at depth 0,
                        // because it strictly shrinks the expected arrow type.
                        if self.env.len() < MAX_VAR {
                            mask[Token::Lam.to_id() as usize] = true;
                        }
                    }
                }

                // Polymorphic elimination/branch forms (require depth budget > 0)
                if *depth_left > 0 {
                    mask[Token::If.to_id() as usize] = true;
                    // Guard `App` so the resulting `Arrow(A, expected)` can always be inhabited
                    // by `Lam` without overflowing `MAX_VAR`.
                    let min_binders_for_expected = arrow_chain_len(expected);
                    if self.env.len() + 1 + min_binders_for_expected < MAX_VAR {
                        mask[Token::App.to_id() as usize] = true;
                    }
                }
            }
            Task::CombineArrow | Task::FinishApp { .. } | Task::PopEnv => {
                unreachable!("internal tasks must be drained before querying valid_mask")
            }
        }

        mask
    }

    /// Return the list of valid next `Token`s.
    pub fn valid_tokens(&self) -> Vec<Token> {
        let mask = self.valid_mask();
        (0..VOCAB_SIZE as u8)
            .filter(|&id| mask[id as usize])
            .filter_map(Token::from_id)
            .collect()
    }

    /// Advance the decoder state by one token, rejecting any token disallowed by `valid_mask()`.
    pub fn step(&mut self, token: Token) -> Result<(), MaskError> {
        let mask = self.valid_mask();
        if !mask[token.to_id() as usize] {
            return Err(MaskError::InvalidToken { token });
        }

        if self.tasks.is_empty() {
            // Only Token::Eos passes the mask when done.
            self.finished_with_eos = true;
            return Ok(());
        }

        self.tokens.push(token);
        let top = self.tasks.pop().expect("non-empty checked above");

        match top {
            Task::ExpectExactToken(_) => {}
            Task::ExpectFreeType { type_depth_left } => match token {
                Token::TInt => self.completed_types.push(Type::Int),
                Token::TBool => self.completed_types.push(Type::Bool),
                Token::TArrow => {
                    let next_d = type_depth_left - 1;
                    self.tasks.push(Task::CombineArrow);
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: next_d,
                    });
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: next_d,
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
                        unreachable!("Lam only allowed for Arrow type");
                    };
                    self.env.push((*arg_ty).clone());
                    self.tasks.push(Task::PopEnv);
                    self.tasks.push(Task::ExpectExpr {
                        expected: *ret_ty,
                        depth_left: depth_left.saturating_sub(1),
                    });
                    let mut type_toks = Vec::new();
                    tokenize_type(&arg_ty, &mut type_toks);
                    for tok in type_toks.into_iter().rev() {
                        self.tasks.push(Task::ExpectExactToken(tok));
                    }
                }
                Token::App => {
                    let remaining_var_slots =
                        MAX_VAR.saturating_sub(self.env.len() + 1 + arrow_chain_len(&expected));
                    let allowed_type_depth = self.max_type_depth.min(remaining_var_slots);
                    self.tasks.push(Task::FinishApp {
                        ret_ty: expected,
                        child_depth: depth_left - 1,
                    });
                    self.tasks.push(Task::ExpectFreeType {
                        type_depth_left: allowed_type_depth,
                    });
                }
                Token::Add | Token::Sub | Token::Eq | Token::Lt => {
                    let child_depth = depth_left - 1;
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Int,
                        depth_left: child_depth,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Int,
                        depth_left: child_depth,
                    });
                }
                Token::If => {
                    let child_depth = depth_left - 1;
                    self.tasks.push(Task::ExpectExpr {
                        expected: expected.clone(),
                        depth_left: child_depth,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected,
                        depth_left: child_depth,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::Bool,
                        depth_left: child_depth,
                    });
                }
                _ => unreachable!("validated by mask"),
            },
            Task::CombineArrow | Task::FinishApp { .. } | Task::PopEnv => {
                unreachable!("internal tasks drained")
            }
        }

        self.drain_internal_tasks();
        Ok(())
    }

    fn drain_internal_tasks(&mut self) {
        while let Some(top) = self.tasks.last() {
            match top {
                Task::CombineArrow => {
                    self.tasks.pop();
                    let ret = self.completed_types.pop().expect("ret type");
                    let arg = self.completed_types.pop().expect("arg type");
                    self.completed_types.push(Type::arrow(arg, ret));
                }
                Task::FinishApp { .. } => {
                    let Some(Task::FinishApp {
                        ret_ty,
                        child_depth,
                    }) = self.tasks.pop()
                    else {
                        unreachable!();
                    };
                    let arg_ty = self.completed_types.pop().expect("app arg type");
                    // Push arg first so func is popped/decoded first.
                    self.tasks.push(Task::ExpectExpr {
                        expected: arg_ty.clone(),
                        depth_left: child_depth,
                    });
                    self.tasks.push(Task::ExpectExpr {
                        expected: Type::arrow(arg_ty, ret_ty),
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

    /// Finalize the decoded token stream into a verified `Expr`.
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

fn arrow_chain_len(mut ty: &Type) -> usize {
    let mut n = 0;
    while let Type::Arrow(_, ret) = ty {
        n += 1;
        ty = ret;
    }
    n
}
