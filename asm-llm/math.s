// The model's arithmetic. No global state: test_math.py calls each function on its own.
// attention, swiglu and exp need the constants of load_exp_constants in v8-v12.

.macro sum4 a, b, c, d
    fadd v\a\().4s, v\a\().4s, v\b\().4s
    fadd v\c\().4s, v\c\().4s, v\d\().4s
    fadd v\a\().4s, v\a\().4s, v\c\().4s
.endm

// An 8-bit number stands for number * scale, and 32 neighbours share one scale.
// A matrix is stored in the order qmatvec reads it: for each 4 rows, for each 32 columns,
// 4 x 32 numbers and then the 4 scales (144 bytes).
.arch_extension dotprod

// x0 = matrix x1 (x4 rows, x5 columns) * vector (numbers x2, scales x3)
.global qmatvec
qmatvec:
1:  mov  x6, x2
    mov  x7, x3
    mov  x8, x5
    movi v31.4s, #0
2:  ldp  q0, q1, [x6], #32
    .irp n, 20, 21, 22, 23          // one row each
    ldp  q2, q3, [x1], #32
    movi v\n\().4s, #0
    sdot v\n\().4s, v2.16b, v0.16b
    sdot v\n\().4s, v3.16b, v1.16b
    .endr
    addp v20.4s, v20.4s, v21.4s
    addp v22.4s, v22.4s, v23.4s
    addp v20.4s, v20.4s, v22.4s     // the 4 row sums
    scvtf v20.4s, v20.4s
    ldr  q4, [x1], #16
    ld1r {v5.4s}, [x7], #4
    fmul v20.4s, v20.4s, v4.4s
    fmla v31.4s, v20.4s, v5.4s
    subs x8, x8, #32
    b.ne 2b
    str  q31, [x0], #16
    subs x4, x4, #4
    b.ne 1b
    ret

// numbers x0 and scales x1 = the x3 floats at x2
.global quantize
quantize:
    mov  w4, #127
    ucvtf s7, w4
1:  ldp  q16, q17, [x2], #32
    ldp  q18, q19, [x2], #32
    ldp  q20, q21, [x2], #32
    ldp  q22, q23, [x2], #32
    movi v0.4s, #0
    .irp n, 16, 17, 18, 19, 20, 21, 22, 23
    fabs v1.4s, v\n\().4s
    fmax v0.4s, v0.4s, v1.4s
    .endr
    fmaxv s0, v0.4s
    fdiv s0, s0, s7
    str  s0, [x1], #4
    dup  v0.4s, v0.s[0]
    .irp n, 16, 17, 18, 19, 20, 21, 22, 23
    fdiv v\n\().4s, v\n\().4s, v0.4s // 0/0 is NaN, which the next line turns into 0
    fcvtas v\n\().4s, v\n\().4s
    .endr
    .macro narrow a, b, c, d
    sqxtn  v\a\().4h, v\a\().4s
    sqxtn2 v\a\().8h, v\b\().4s
    sqxtn  v\c\().4h, v\c\().4s
    sqxtn2 v\c\().8h, v\d\().4s
    sqxtn  v\a\().8b, v\a\().8h
    sqxtn2 v\a\().16b, v\c\().8h
    .endm
    narrow 16, 17, 18, 19
    narrow 20, 21, 22, 23
    stp  q16, q20, [x0], #32
    subs x3, x3, #32
    b.ne 1b
    ret

// x0 = row x2 of matrix x1 (x3 columns), as floats
.global embed
embed:
    lsr  x4, x3, #5
    mov  x5, #144
    mul  x4, x4, x5                 // bytes per 4 rows
    lsr  x6, x2, #2
    madd x1, x6, x4, x1
    and  x2, x2, #3
    add  x4, x1, #128
    add  x4, x4, x2, lsl #2         // scale
    add  x1, x1, x2, lsl #5         // numbers
1:  ldp  q0, q1, [x1]
    ldr  s2, [x4]
    add  x1, x1, x5
    add  x4, x4, x5
    .macro scale n
    scvtf v\n\().4s, v\n\().4s
    fmul v\n\().4s, v\n\().4s, v2.s[0]
    .endm
    .macro widen from
    sshll  v4.8h, v\from\().8b, #0
    sshll2 v5.8h, v\from\().16b, #0
    sshll  v16.4s, v4.4h, #0
    sshll2 v17.4s, v4.8h, #0
    sshll  v18.4s, v5.4h, #0
    sshll2 v19.4s, v5.8h, #0
    scale 16
    scale 17
    scale 18
    scale 19
    stp  q16, q17, [x0], #32
    stp  q18, q19, [x0], #32
    .endm
    widen 0
    widen 1
    subs x3, x3, #32
    b.ne 1b
    ret


// x0 = x1 / rms(x1) * weights x2 (DIM numbers)
.global rmsnorm
rmsnorm:
    movi v4.4s, #0
    movi v5.4s, #0
    mov  x3, x1
    mov  x4, #DIM
1:  ldp  q0, q1, [x3], #32
    fmla v4.4s, v0.4s, v0.4s
    fmla v5.4s, v1.4s, v1.4s
    subs x4, x4, #8
    b.ne 1b
    fadd v4.4s, v4.4s, v5.4s
    faddp v4.4s, v4.4s, v4.4s
    faddp s4, v4.2s
    mov  w4, #DIM
    ucvtf s5, w4
    fdiv s4, s4, s5
    ldr  s5, =0x3727c5ac            // 1e-5
    fadd s4, s4, s5
    fsqrt s4, s4
    fmov s5, #1.0
    fdiv s4, s5, s4
    mov  x4, #DIM
2:  ldp  q0, q1, [x1], #32
    ldp  q2, q3, [x2], #32
    fmul v0.4s, v0.4s, v2.4s
    fmul v1.4s, v1.4s, v3.4s
    fmul v0.4s, v0.4s, v4.s[0]
    fmul v1.4s, v1.4s, v4.s[0]
    stp  q0, q1, [x0], #32
    subs x4, x4, #8
    b.ne 2b
    ret

// rotate each pair of x0 (DIM numbers) by the angles x1: HS/2 cosines, then HS/2 sines
.global rope
rope:
    mov  x3, #HEADS
1:  mov  x4, x1
    add  x5, x1, #(HS * 2)
    mov  x6, #(HS / 2)
2:  ld2  {v0.4s, v1.4s}, [x0]
    ldr  q2, [x4], #16
    ldr  q3, [x5], #16
    fmul v4.4s, v0.4s, v2.4s
    fmls v4.4s, v1.4s, v3.4s
    fmul v5.4s, v0.4s, v3.4s
    fmla v5.4s, v1.4s, v2.4s
    st2  {v4.4s, v5.4s}, [x0], #32
    subs x6, x6, #4
    b.ne 2b
    subs x3, x3, #1
    b.ne 1b
    ret

// attention of all heads. x0 = output, x1 = q, x2 = K, x3 = V (one row of DIM per position),
// x4 = number of positions, x5 = room for x4 + 3 scores
.global attention
attention:
    stp  x30, x19, [sp, #-32]!
    stp  x20, x21, [sp, #16]
    mov  x19, x5
    mov  x20, x4
    mov  x4, x0
    mov  x8, #(DIM * 4)
    mov  x0, #HEADS
head:
    // score[t] = q . k[t] / sqrt(HS)
    ldr  s20, =INV_SQRT_HS
    mov  x7, x19
    mov  x6, x2
    mov  x5, x20
1:  mov  x9, x1
    mov  x10, x6
    mov  x11, #HS
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
2:  ldp  q4, q5, [x9], #32
    ldp  q6, q7, [x9], #32
    ldp  q16, q17, [x10], #32
    ldp  q18, q19, [x10], #32
    fmla v0.4s, v4.4s, v16.4s
    fmla v1.4s, v5.4s, v17.4s
    fmla v2.4s, v6.4s, v18.4s
    fmla v3.4s, v7.4s, v19.4s
    subs x11, x11, #16
    b.ne 2b
    sum4 0, 1, 2, 3
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    fmul s0, s0, s20
    str  s0, [x7], #4
    add  x6, x6, x8
    subs x5, x5, #1
    b.ne 1b
    // softmax. Fill up the last vector with a score that comes out as ~0
    ldr  s0, =0xf149f2ca            // -1e30
    str  s0, [x7]
    stp  s0, s0, [x7, #4]
    mov  x7, x19
    mov  x5, x20
    ldr  s21, [x7]
    mov  x9, x7
3:  ldr  s0, [x9], #4
    fmax s21, s21, s0
    subs x5, x5, #1
    b.ne 3b
    dup  v21.4s, v21.s[0]
    movi v22.4s, #0
    add  x5, x20, #3
    lsr  x5, x5, #2                 // vectors = ceil(positions / 4)
    mov  x9, x7
    mov  x10, x5
4:  ldr  q0, [x9]
    fsub v0.4s, v0.4s, v21.4s
    bl   exp
    str  q0, [x9], #16
    fadd v22.4s, v22.4s, v0.4s
    subs x10, x10, #1
    b.ne 4b
    faddp v22.4s, v22.4s, v22.4s
    faddp s22, v22.2s
    fmov s0, #1.0
    fdiv s22, s0, s22
    // output = sum of score[t] * v[t]
    mov  x9, x4
    mov  x11, #HS
5:  str  xzr, [x9], #8
    subs x11, x11, #2
    b.ne 5b
    mov  x6, x3
    mov  x5, x20
6:  ldr  s0, [x7], #4
    fmul s0, s0, s22
    mov  x9, x4
    mov  x10, x6
    mov  x11, #HS
7:  ldp  q1, q2, [x10], #32
    ldp  q3, q4, [x9]
    fmla v3.4s, v1.4s, v0.s[0]
    fmla v4.4s, v2.4s, v0.s[0]
    stp  q3, q4, [x9], #32
    subs x11, x11, #8
    b.ne 7b
    add  x6, x6, x8
    subs x5, x5, #1
    b.ne 6b
    add  x1, x1, #(HS * 4)
    add  x2, x2, #(HS * 4)
    add  x3, x3, #(HS * 4)
    add  x4, x4, #(HS * 4)
    subs x0, x0, #1
    b.ne head
    ldp  x20, x21, [sp, #16]
    ldp  x30, x19, [sp], #32
    ret

// x0 = x0 * sigmoid(x0) * x1 (HID numbers)
.global swiglu
swiglu:
    mov  x5, x30
    mov  x2, #HID
1:  ldr  q5, [x0]
    fneg v0.4s, v5.4s
    bl   exp
    fadd v0.4s, v0.4s, v10.4s
    fdiv v5.4s, v5.4s, v0.4s
    ldr  q6, [x1], #16
    fmul v5.4s, v5.4s, v6.4s
    str  q5, [x0], #16
    subs x2, x2, #4
    b.ne 1b
    ret  x5

// v0 = e^v0, four at once: 2^n * polynomial(remainder). Uses v1-v4.
.global exp
exp:
    fmax v0.4s, v0.4s, v11.4s
    fmin v0.4s, v0.4s, v12.4s
    fmul v1.4s, v0.4s, v8.s[0]
    frintn v1.4s, v1.4s
    fcvtzs v4.4s, v1.4s
    fmls v0.4s, v1.4s, v8.s[1]
    fmls v0.4s, v1.4s, v8.s[2]
    dup  v2.4s, v9.s[3]
    dup  v3.4s, v9.s[2]
    fmla v3.4s, v2.4s, v0.4s
    dup  v2.4s, v9.s[1]
    fmla v2.4s, v3.4s, v0.4s
    dup  v3.4s, v8.s[3]
    fmla v3.4s, v2.4s, v0.4s
    dup  v2.4s, v9.s[0]
    fmla v2.4s, v3.4s, v0.4s
    mov  v3.16b, v10.16b
    fmla v3.4s, v2.4s, v0.4s
    mov  v2.16b, v10.16b
    fmla v2.4s, v3.4s, v0.4s
    shl  v4.4s, v4.4s, #23
    add  v0.4s, v2.4s, v4.4s
    ret

// w0 = index of the largest of the x1 numbers at x0 (the first one if there are several)
.global argmax
argmax:
    mov  x2, x0
    ldr  q4, [x0]
1:  ldp  q0, q1, [x2], #32
    ldp  q2, q3, [x2], #32
    fmax v0.4s, v0.4s, v1.4s
    fmax v2.4s, v2.4s, v3.4s
    fmax v0.4s, v0.4s, v2.4s
    fmax v4.4s, v4.4s, v0.4s
    subs x1, x1, #16
    b.ne 1b
    fmaxv s4, v4.4s
    dup  v4.4s, v4.s[0]
    mov  x2, x0
2:  ldr  q0, [x2], #16
    fcmeq v0.4s, v0.4s, v4.4s
    umaxv s0, v0.4s
    fmov w3, s0
    cbz  w3, 2b
    sub  x2, x2, #16
3:  ldr  s0, [x2], #4
    fcmp s0, s4
    b.ne 3b
    sub  x0, x2, x0
    lsr  x0, x0, #2
    sub  x0, x0, #1
    ret

// v8-v12 hold these for exp() all the time
.global load_exp_constants
load_exp_constants:
    adr  x0, exp_constants
    ldp  q8, q9, [x0]
    ldp  q10, q11, [x0, #32]
    ldr  q12, [x0, #64]
    ret
.balign 16
.global exp_constants
exp_constants:
    .float 1.44269504, 0.693359375, -2.12194440e-4, 0.16666667      // 1/ln2, ln2 in two parts, 1/3!
    .float 0.5, 0.041666668, 0.008333334, 0.0013888889              // 1/2! 1/4! 1/5! 1/6!
    .float 1.0, 1.0, 1.0, 1.0
    .float -86.0, -86.0, -86.0, -86.0
    .float 86.0, 86.0, 86.0, 86.0
