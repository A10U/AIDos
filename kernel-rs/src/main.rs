#![no_std]
#![no_main]

mod protocol;
mod uart;

use heapless::Vec;
use protocol::{Kernel, MAX_LINE, Reply};

core::arch::global_asm!(
    ".section .text.boot, \"ax\"",
    ".global _start",
    "_start:",
    "ldr x0, =__stack_top",
    "mov sp, x0",
    "ldr x0, =__bss_start",
    "ldr x1, =__bss_end",
    "1: cmp x0, x1",
    "b.hs 2f",
    "stp xzr, xzr, [x0], #16",
    "b 1b",
    "2: bl kmain",
);

#[unsafe(no_mangle)]
extern "C" fn kmain() -> ! {
    uart::init();
    uart::write_line(br#"{"event":"ready"}"#);

    let mut kernel = Kernel::default();
    let mut line = Vec::<u8, MAX_LINE>::new();
    let mut too_long = false;
    // shortcut: busy-polls and keeps one host core at 100%, use timer/UART interrupts + wfi before soak tests
    loop {
        if let Some(reply) = kernel.stop_if_timed_out(now_ms()) {
            send(&reply);
        }
        let Some(byte) = uart::read() else { continue };
        // a terminal ends lines with \r, a pipe with \n
        if byte != b'\n' && byte != b'\r' {
            too_long |= line.push(byte).is_err();
            continue;
        }
        if too_long {
            send(&Reply::error(None, "line_too_long"));
        } else if !line.is_empty() {
            send(&kernel.handle(&line, now_ms()));
        }
        line.clear();
        too_long = false;
    }
}

fn send(reply: &Reply) {
    // 512 fits the longest reply: a 64-byte task_id grows to 384 when every byte is \u-escaped
    let json = serde_json_core::to_vec::<_, 512>(reply).expect("reply fits");
    uart::write_line(&json);
}

fn now_ms() -> u64 {
    let (ticks, per_second): (u64, u64);
    // SAFETY: reading the CPU's timer registers has no side effects
    unsafe {
        core::arch::asm!("mrs {}, cntvct_el0", "mrs {}, cntfrq_el0", out(reg) ticks, out(reg) per_second);
    }
    ticks * 1000 / per_second
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    uart::write_line(br#"{"event":"panic"}"#);
    loop {
        core::hint::spin_loop();
    }
}
