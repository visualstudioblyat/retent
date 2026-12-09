// Two struct pointers, both copied to callee-save registers.
// At -O1, the compiler saves rdi→rbx and rsi→rbp (or r12/r13).
// This forces the SSA builder to lose the param→register link,
// exercising the merge heuristic (strategy 3) with two plausible owners.
//
// Alpha (rdi→rbx): offsets 0x10, 0x18, 0x20
// Beta  (rsi→r12): offsets 0x18, 0x20, 0x28
// Shared offsets: 0x18, 0x20. Distinctive: Alpha 0x10, Beta 0x28.
#include <stdio.h>

struct Alpha {
    long pad[2];       // 0x00–0x0F
    long unique_a;     // 0x10
    long shared_1;     // 0x18
    long shared_2;     // 0x20
};

struct Beta {
    long pad[3];       // 0x00–0x17
    long shared_1;     // 0x18
    long shared_2;     // 0x20
    long unique_b;     // 0x28
};

// Use printf to force the compiler to callee-save both pointers.
void copied_two_structs(struct Alpha *a, struct Beta *b) {
    printf("%ld\n", a->unique_a);    // 0x10 — distinctive Alpha
    printf("%ld\n", a->shared_1);    // 0x18 — shared
    printf("%ld\n", a->shared_2);    // 0x20 — shared
    printf("%ld\n", b->shared_1);    // 0x18 — shared
    printf("%ld\n", b->shared_2);    // 0x20 — shared
    printf("%ld\n", b->unique_b);    // 0x28 — distinctive Beta
}

int main(void) {
    struct Alpha a = {{0}, 1, 2, 3};
    struct Beta b = {{0}, 4, 5, 6};
    copied_two_structs(&a, &b);
    return 0;
}
