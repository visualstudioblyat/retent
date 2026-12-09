// Two independent struct pointers with one shared offset.
// Tests that the decompiler does NOT merge accesses from param B into param A.
struct Alpha {
    long pad[4];       // 0x00–0x1F
    long unique_a;     // 0x20 (distinctive to Alpha)
    long shared;       // 0x28 (shared offset with Beta)
    int flags_a;       // 0x30 (distinctive to Alpha)
};

struct Beta {
    long pad[5];       // 0x00–0x27
    long shared;       // 0x28 (shared offset with Alpha)
    long unique_b;     // 0x30 (distinctive to Beta — same offset, different struct!)
    int flags_b;       // 0x38 (distinctive to Beta)
};

volatile long sink;

// Param A (rdi) = Alpha*, Param B (rsi) = Beta*
// Both accessed at offset 0x28. Alpha also at 0x20, 0x30. Beta also at 0x30, 0x38.
void two_structs(struct Alpha *a, struct Beta *b) {
    // Alpha accesses
    sink = a->unique_a;    // rdi+0x20
    sink = a->shared;      // rdi+0x28
    sink = a->flags_a;     // rdi+0x30

    // Beta accesses (rsi saved to callee-save register in practice)
    sink = b->shared;      // rsi+0x28
    sink = b->unique_b;    // rsi+0x30
    sink = b->flags_b;     // rsi+0x38
}

int main(void) {
    struct Alpha a = {0};
    struct Beta b = {0};
    two_structs(&a, &b);
    return 0;
}
