// Embed the release coefficients in the shared library on ELF and Mach-O.
#ifdef __APPLE__
.section __TEXT,__const
#define SYMBOL(x) _##x
#define HIDDEN(x) .private_extern x
#else
.section .rodata
#define SYMBOL(x) x
#define HIDDEN(x) .hidden x
#endif
.p2align 3
.globl SYMBOL(s85_finite_data)
HIDDEN(SYMBOL(s85_finite_data))
SYMBOL(s85_finite_data):
.incbin "data/finite.s85"
.globl SYMBOL(s85_finite_end)
HIDDEN(SYMBOL(s85_finite_end))
SYMBOL(s85_finite_end):
.p2align 3
.globl SYMBOL(s85_grid_data)
HIDDEN(SYMBOL(s85_grid_data))
SYMBOL(s85_grid_data):
.incbin "data/grids.s85"
.globl SYMBOL(s85_grid_end)
HIDDEN(SYMBOL(s85_grid_end))
SYMBOL(s85_grid_end):
#ifndef __APPLE__
.section .note.GNU-stack,"",@progbits
#endif
