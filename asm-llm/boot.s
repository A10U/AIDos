// A language model on bare metal: no OS, no libc, no compiler. ARM64 on QEMU "virt".
//
// Serial in:  one line of token ids, "1 9038 2501 263 931\n" (the host does the tokenizing)
// Serial out: the story, then 0x04 and "<ticks> <ticks per second> <tokens>\n"
//
// The weights are 8-bit numbers (see math.s). run.py writes them, config.inc (DIM HID LAYERS
// HEADS HS VOCAB SEQ) and weights.inc (where each matrix is).
// Fixed registers: x19 UART, x20 position, x29 this layer's row in the K cache,
// v8-v12 constants for exp(). Everything else is scratch.
.include "config.inc"
.include "weights.inc"

.text
.global _start
_start:
    ldr  x0, =stack_top
    mov  sp, x0
    ldr  x0, =vectors
    msr  vbar_el1, x0
    mov  x0, #(3 << 20)             // allow floating point and NEON
    msr  cpacr_el1, x0
    // Map memory 1:1. Without the MMU all RAM is uncached, which is hopelessly slow.
    ldr  x0, =page_table
    msr  ttbr0_el1, x0
    mov  x0, #0xff00                // attribute 0: device, attribute 1: cached RAM
    msr  mair_el1, x0
    ldr  x0, =0x803519              // 39-bit addresses, 4K pages, cached table walks
    msr  tcr_el1, x0
    tlbi vmalle1
    dsb  ish
    isb
    mrs  x0, sctlr_el1
    ldr  x1, =0x1005                // MMU, data cache, instruction cache
    orr  x0, x0, x1
    msr  sctlr_el1, x0
    isb

    ldr  x19, =0x09000000           // PL011 serial port
    mov  w0, #0x70
    str  w0, [x19, #0x2c]
    mov  w0, #0x301
    str  w0, [x19, #0x30]
    bl   load_exp_constants
    mov  w0, #'>'
    bl   putc
    mov  w0, #'\n'
    bl   putc

// ---- main loop: read a prompt, write a story ----
main:
    bl   read_prompt                // x26 = number of prompt tokens
    cbz  x26, main
    ldr  x27, =prompt
    ldr  w25, [x27]                 // current token
    mov  x20, #0
    mrs  x28, cntvct_el0
generate:
    mov  w0, w25
    bl   forward
    add  x20, x20, #1
    cmp  x20, x26
    b.hs 1f
    ldr  w25, [x27, x20, lsl #2]    // still inside the prompt
    b    2f
1:  ldr  x0, =logits
    ldr  x1, =VOCAB
    bl   argmax
    mov  w25, w0
2:  cmp  w25, #1                    // token 1 ends the story
    b.eq 3f
    mov  w0, w25
    bl   put_token
    cmp  x20, #SEQ
    b.lo generate
3:  mrs  x24, cntvct_el0
    sub  x24, x24, x28
    mov  w0, #4
    bl   putc
    mov  x0, x24
    bl   put_number
    mov  w0, #' '
    bl   putc
    mrs  x0, cntfrq_el0
    bl   put_number
    mov  w0, #' '
    bl   putc
    mov  x0, x20
    bl   put_number
    mov  w0, #'\n'
    bl   putc
    b    main

// ---- the transformer: token w0 at position x20 -> logits ----
forward:
    stp  x30, x25, [sp, #-64]!
    stp  x26, x27, [sp, #16]
    str  x28, [sp, #32]
    mov  w2, w0
    ldr  x0, =x_
    ldr  x1, =embedding
    mov  x3, #DIM
    bl   embed

    mov  x2, #(DIM * 4)
    ldr  x29, =k_cache
    umaddl x29, w20, w2, x29
    ldr  x22, =rms_att
    ldr  x23, =wq
    ldr  x24, =rms_ffn
    ldr  x25, =w1
    mov  x21, #LAYERS
layer:
    ldr  x0, =xb
    ldr  x1, =x_
    mov  x2, x22
    bl   rmsnorm
    // q, k, v = projections of the normalized input
    ldr  x2, =xb
    bl   quantize_input
    ldr  x0, =q_
    mov  x1, x23
    bl   project
    mov  x0, x29
    ldr  x1, =(wk - wq)
    add  x1, x1, x23
    bl   project
    ldr  x0, =(v_cache - k_cache)
    add  x0, x0, x29
    ldr  x1, =(wv - wq)
    add  x1, x1, x23
    bl   project
    ldr  x1, =rope_table
    mov  x2, #(HS * 4)
    madd x28, x20, x2, x1
    ldr  x0, =q_
    mov  x1, x28
    bl   rope
    mov  x0, x29
    mov  x1, x28
    bl   rope
    ldr  x0, =xb2
    ldr  x1, =q_
    mov  x2, #(DIM * 4)
    msub x2, x20, x2, x29           // K row of position 0
    ldr  x3, =(v_cache - k_cache)
    add  x3, x3, x2
    add  x4, x20, #1
    ldr  x5, =scores
    bl   attention
    ldr  x2, =xb2
    bl   quantize_input
    ldr  x0, =xb
    ldr  x1, =(wo - wq)
    add  x1, x1, x23
    bl   project
    bl   add_residual
    // feed forward: w2(silu(w1 x) * w3 x)
    ldr  x0, =xb
    ldr  x1, =x_
    mov  x2, x24
    bl   rmsnorm
    ldr  x2, =xb
    bl   quantize_input
    ldr  x0, =hb
    mov  x1, x25
    mov  x4, #HID
    bl   project_rows
    ldr  x0, =hb2
    ldr  x1, =(w3 - w1)
    add  x1, x1, x25
    mov  x4, #HID
    bl   project_rows
    ldr  x0, =hb
    ldr  x1, =hb2
    bl   swiglu
    ldr  x0, =input
    ldr  x1, =input_scales
    ldr  x2, =hb
    mov  x3, #HID
    bl   quantize
    ldr  x0, =xb
    ldr  x1, =(w2 - w1)
    add  x1, x1, x25
    ldr  x2, =input
    ldr  x3, =input_scales
    mov  x4, #DIM
    mov  x5, #HID
    bl   qmatvec
    bl   add_residual

    add  x22, x22, #(DIM * 4)
    add  x24, x24, #(DIM * 4)
    ldr  x0, =(DIM * DIM / 32 * 36)
    add  x23, x23, x0
    ldr  x0, =(DIM * HID / 32 * 36)
    add  x25, x25, x0
    ldr  x0, =(SEQ * DIM * 4)
    add  x29, x29, x0
    subs x21, x21, #1
    b.ne layer

    ldr  x0, =x_
    mov  x1, x0
    ldr  x2, =rms_final
    bl   rmsnorm
    ldr  x2, =x_
    bl   quantize_input
    ldr  x0, =logits
    ldr  x1, =embedding
    ldr  x4, =VOCAB
    bl   project_rows
    ldr  x28, [sp, #32]
    ldp  x26, x27, [sp, #16]
    ldp  x30, x25, [sp], #64
    ret

quantize_input:                     // input = the DIM floats at x2
    ldr  x0, =input
    ldr  x1, =input_scales
    mov  x3, #DIM
    b    quantize

project:                            // x0 = matrix x1 (DIM rows) * input
    mov  x4, #DIM
project_rows:                       // x0 = matrix x1 (x4 rows) * input
    ldr  x2, =input
    ldr  x3, =input_scales
    mov  x5, #DIM
    b    qmatvec

.include "../math.s"

add_residual:                       // x_ += xb
    ldr  x0, =x_
    ldr  x1, =xb
    mov  x2, #DIM
1:  ldp  q0, q1, [x0]
    ldp  q2, q3, [x1], #32
    fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    stp  q0, q1, [x0], #32
    subs x2, x2, #8
    b.ne 1b
    ret

// ---- serial port ----
read_prompt:                        // fills prompt, x26 = count. Ignores what does not fit.
    mov  x26, #0
    mov  x1, #0                     // number being read
    mov  x2, #0                     // digits seen
    mov  x5, #10
    ldr  x3, =prompt
    ldr  x6, =VOCAB
1:  ldr  w4, [x19, #0x18]
    tbnz w4, #4, 1b
    ldr  w0, [x19]
    and  w0, w0, #0xff
    sub  w4, w0, #'0'
    cmp  w4, #9
    b.hi 2f
    madd x1, x1, x5, x4
    add  x2, x2, #1
    b    1b
2:  cbz  x2, 3f
    cmp  x1, x6                     // not a token
    b.hs 3f
    cmp  x26, #SEQ
    b.hs 3f
    str  w1, [x3, x26, lsl #2]
    add  x26, x26, #1
3:  mov  x1, #0
    mov  x2, #0
    cmp  w0, #'\n'
    b.ne 1b
    ret

put_token:                          // text of token w0
    ldr  x1, =token_offsets
    add  x1, x1, w0, uxtw #2
    ldp  w2, w3, [x1]
    ldr  x1, =token_text
    add  x4, x1, x3
    add  x3, x1, x2
    // every access to the chip is slow, so fill its 16-byte buffer without asking in between
1:  cmp  x3, x4
    b.hs 2f
3:  ldr  w0, [x19, #0x18]
    tbz  w0, #7, 3b                 // wait until the buffer is empty
    mov  x5, #16
4:  ldrb w0, [x3], #1
    str  w0, [x19]
    cmp  x3, x4
    b.hs 2f
    subs x5, x5, #1
    b.ne 4b
    b    1b
2:  ret

put_number:                         // x0 in decimal
    mov  x9, x30
    mov  x3, sp
    sub  sp, sp, #32
    mov  x4, x3
    mov  x5, #10
1:  udiv x6, x0, x5
    msub x7, x6, x5, x0
    add  w7, w7, #'0'
    strb w7, [x3, #-1]!
    mov  x0, x6
    cbnz x0, 1b
2:  ldrb w0, [x3], #1
    bl   putc
    cmp  x3, x4
    b.ne 2b
    add  sp, sp, #32
    ret  x9

putc:
    ldr  w1, [x19, #0x18]
    tbnz w1, #5, putc
    str  w0, [x19]
    ret

fault:                              // any CPU exception: say so and power off
    mov  w0, #'!'
    str  w0, [x19]
    ldr  x0, =0x84000008
    hvc  #0
    b    .

.balign 2048
vectors:
    .rept 16
    b    fault
    .balign 128
    .endr

.data
.balign 4096
page_table:                         // 1 GB blocks
    .quad 0x0060000000000401        // devices, never executable
    .quad 0x0000000040000705        // RAM
    .fill 510, 8, 0
.balign 64
rope_table:    .incbin "rope.bin"
token_offsets: .incbin "token_offsets.bin"
token_text:    .incbin "token_text.bin"
.balign 64
weights:       .incbin "weights.bin"

.bss
.balign 64
x_:      .skip DIM * 4
xb:      .skip DIM * 4
xb2:     .skip DIM * 4
q_:      .skip DIM * 4
hb:      .skip HID * 4
hb2:     .skip HID * 4
scores:  .skip SEQ * 4 + 16
.balign 64
logits:  .skip VOCAB * 4
prompt:  .skip SEQ * 4
input:   .skip HID                  // 8-bit input of the next matrix, HID > DIM
input_scales: .skip HID / 32 * 4
.balign 64
k_cache: .skip LAYERS * SEQ * DIM * 4
v_cache: .skip LAYERS * SEQ * DIM * 4
.balign 16
         .skip 65536
stack_top:
