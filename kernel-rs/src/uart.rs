//! PL011 serial port, polled.

const BASE: usize = 0x0900_0000; // QEMU virt; Raspberry Pi 4 has the same chip at 0xFE20_1000

const DR: *mut u32 = BASE as *mut u32;
const FR: *mut u32 = (BASE + 0x18) as *mut u32;
const LCR_H: *mut u32 = (BASE + 0x2c) as *mut u32;
const CR: *mut u32 = (BASE + 0x30) as *mut u32;

const FR_RX_EMPTY: u32 = 1 << 4;
const FR_TX_FULL: u32 = 1 << 5;

// SAFETY (all functions): the addresses above are the board's PL011 registers,
// and the kernel runs on one core with no interrupts, so accesses never race.

pub fn init() {
    unsafe {
        LCR_H.write_volatile(0b11 << 5 | 1 << 4); // 8 data bits, FIFOs on
        CR.write_volatile(1 << 9 | 1 << 8 | 1); // receive, transmit, UART on
    }
}

pub fn read() -> Option<u8> {
    unsafe { (FR.read_volatile() & FR_RX_EMPTY == 0).then(|| DR.read_volatile() as u8) }
}

pub fn write_line(line: &[u8]) {
    for &byte in line.iter().chain(b"\n") {
        unsafe {
            while FR.read_volatile() & FR_TX_FULL != 0 {}
            DR.write_volatile(byte.into());
        }
    }
}
