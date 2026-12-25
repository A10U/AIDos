ENTRY(_start)
SECTIONS {
    /* QEMU virt RAM starts at 0x40000000 and QEMU puts the device tree there */
    . = 0x40080000;
    .text : { KEEP(*(.text.boot)) *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    .data : { *(.data .data.*) }
    .bss (NOLOAD) : ALIGN(16) {
        __bss_start = .;
        *(.bss .bss.* COMMON)
        . = ALIGN(16);
        __bss_end = .;
    }
    /* a 4096-byte line of "[" recurses the JSON parser past 1M in debug builds */
    . += 4M;
    __stack_top = .;
    /DISCARD/ : { *(.comment) *(.eh_frame*) }
}
