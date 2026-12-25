// Test tools, only for macOS: calls one function of math.s and reports what it did to the registers.
.include "config.inc"
.text

// probe(x0 = function, x1 = its 8 arguments, x2 = registers {q0, q8-q15, x19-x28})
// Loads the registers, calls the function, writes them back, returns its x0.
.global probe
.balign 4
probe:
    stp  x29, x30, [sp, #-176]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
    stp  d8, d9, [sp, #96]
    stp  d10, d11, [sp, #112]
    stp  d12, d13, [sp, #128]
    stp  d14, d15, [sp, #144]
    str  x2, [sp, #160]
    mov  x16, x0
    mov  x17, x1
    .macro registers op, base
    \op  q8, q9, [\base, #16]
    \op  q10, q11, [\base, #48]
    \op  q12, q13, [\base, #80]
    \op  q14, q15, [\base, #112]
    \op  x19, x20, [\base, #144]
    \op  x21, x22, [\base, #160]
    \op  x23, x24, [\base, #176]
    \op  x25, x26, [\base, #192]
    \op  x27, x28, [\base, #208]
    .endm
    ldr  q0, [x2]
    registers ldp, x2
    ldp  x0, x1, [x17]
    ldp  x2, x3, [x17, #16]
    ldp  x4, x5, [x17, #32]
    ldp  x6, x7, [x17, #48]
    blr  x16
    ldr  x16, [sp, #160]
    str  q0, [x16]
    registers stp, x16
    ldp  x19, x20, [sp, #16]
    ldp  x21, x22, [sp, #32]
    ldp  x23, x24, [sp, #48]
    ldp  x25, x26, [sp, #64]
    ldp  x27, x28, [sp, #80]
    ldp  d8, d9, [sp, #96]
    ldp  d10, d11, [sp, #112]
    ldp  d12, d13, [sp, #128]
    ldp  d14, d15, [sp, #144]
    ldp  x29, x30, [sp], #176
    ret

// reads x1 bytes at x0 and does nothing with them: the speed limit for any function
.global read_memory
.balign 16
read_memory:
1:  ldp  q0, q1, [x0], #32
    ldp  q2, q3, [x0], #32
    ldp  q4, q5, [x0], #32
    ldp  q6, q7, [x0], #32
    subs x1, x1, #128
    b.hi 1b
    ret

.balign 16
.include "../math.s"
