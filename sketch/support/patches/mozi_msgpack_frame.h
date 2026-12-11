// Bounded, allocation-free MessagePack framing for RPClite 0.3.0 / 0.3.1.
// Return a complete object's byte count, 0 for incomplete, -1 for invalid/oversize.
#pragma once
#include <stddef.h>
#include <stdint.h>
namespace mozi_msgpack {
// MessagePack type tags and encoded widths; not application tuning parameters.
enum Tag : uint8_t {
    POSITIVE_FIXINT_MAX = 0x7F, NEGATIVE_FIXINT_MIN = 0xE0,
    FIXMAP = 0x80, FIXARRAY = 0x90, FIXSTR = 0xA0,
    NIL = 0xC0, FALSE_VALUE = 0xC2, TRUE_VALUE = 0xC3,
    BIN8 = 0xC4, BIN16 = 0xC5, BIN32 = 0xC6,
    EXT8 = 0xC7, EXT16 = 0xC8, EXT32 = 0xC9,
    FLOAT32 = 0xCA, FLOAT64 = 0xCB,
    UINT8 = 0xCC, UINT16 = 0xCD, UINT32 = 0xCE, UINT64 = 0xCF,
    INT8 = 0xD0, INT16 = 0xD1, INT32 = 0xD2, INT64 = 0xD3,
    FIXEXT1 = 0xD4, FIXEXT2 = 0xD5, FIXEXT4 = 0xD6, FIXEXT8 = 0xD7, FIXEXT16 = 0xD8,
    STR8 = 0xD9, STR16 = 0xDA, STR32 = 0xDB,
    ARRAY16 = 0xDC, ARRAY32 = 0xDD, MAP16 = 0xDE, MAP32 = 0xDF,
};
constexpr uint8_t NIBBLE_MASK = 0xF0, PREFIX_MASK = 0xE0, NIBBLE_LENGTH = 0x0F, STRING_LENGTH = 0x1F;
constexpr unsigned MAX_DEPTH = 16, FRAME_BYTE_BITS = 8, MAP_FIELDS = 2;
constexpr unsigned BYTE_WIDTH = 1, WORD_WIDTH = 2, DWORD_WIDTH = 4, QWORD_WIDTH = 8;
constexpr unsigned EXT_TYPE_BYTES = 1, EXT_LARGE_BYTES = 16;
constexpr uint8_t RPC_SHORT_ENVELOPE = 0x93, RPC_LONG_ENVELOPE = 0x94;
constexpr unsigned RPC_BUFFER_DIVISOR = 4;  // Mirrors pinned RPClite frame budget.
}  // namespace mozi_msgpack

// Track remaining children iteratively; reject nesting/size before reading payloads.
static int moziMsgpackFrame(const uint8_t* data, size_t size, size_t limit) {
    using namespace mozi_msgpack;
    size_t pos = 0;
    uint64_t pending = 1;
    uint64_t remaining[MAX_DEPTH] = {1};
    unsigned depth = 0;
    while (pending) {
        while (!remaining[depth]) --depth;
        if (pos >= size) return 0;
        const uint8_t tag = data[pos++];
        --pending;
        --remaining[depth];
        uint64_t payload = 0, children = 0;
        unsigned width = 0;
        bool variable = false, map = false, container = false, extension = false;
        if (tag <= POSITIVE_FIXINT_MAX || tag >= NEGATIVE_FIXINT_MIN || tag == NIL || tag == FALSE_VALUE || tag == TRUE_VALUE) {}
        else if ((tag & NIBBLE_MASK) == FIXMAP) children = MAP_FIELDS*(tag & NIBBLE_LENGTH);
        else if ((tag & NIBBLE_MASK) == FIXARRAY) children = tag & NIBBLE_LENGTH;
        else if ((tag & PREFIX_MASK) == FIXSTR) payload = tag & STRING_LENGTH;
        else switch (tag) {
            case BIN8: case STR8: width=BYTE_WIDTH; variable=true; break;
            case BIN16: case STR16: width=WORD_WIDTH; variable=true; break;
            case BIN32: case STR32: width=DWORD_WIDTH; variable=true; break;
            case EXT8: width=BYTE_WIDTH; variable=true; extension=true; break;
            case EXT16: width=WORD_WIDTH; variable=true; extension=true; break;
            case EXT32: width=DWORD_WIDTH; variable=true; extension=true; break;
            case FLOAT32: case UINT32: case INT32: payload=DWORD_WIDTH; break;
            case FLOAT64: case UINT64: case INT64: payload=QWORD_WIDTH; break;
            case UINT8: case INT8: payload=BYTE_WIDTH; break;
            case UINT16: case INT16: payload=WORD_WIDTH; break;
            case FIXEXT1: payload=EXT_TYPE_BYTES + BYTE_WIDTH; break;
            case FIXEXT2: payload=EXT_TYPE_BYTES + WORD_WIDTH; break;
            case FIXEXT4: payload=EXT_TYPE_BYTES + DWORD_WIDTH; break;
            case FIXEXT8: payload=EXT_TYPE_BYTES + QWORD_WIDTH; break;
            case FIXEXT16: payload=EXT_TYPE_BYTES + EXT_LARGE_BYTES; break;
            case ARRAY16: width=WORD_WIDTH; container=true; break;
            case ARRAY32: width=DWORD_WIDTH; container=true; break;
            case MAP16: width=WORD_WIDTH; container=true; map=true; break;
            case MAP32: width=DWORD_WIDTH; container=true; map=true; break;
            default: return -1; // reserved 0xc1
        }
        if (width) {
            if (width > size-pos) return 0;
            uint64_t length=0;
            for (unsigned index=0; index<width; ++index) length=(length<<FRAME_BYTE_BITS)|data[pos++];
            if (container) children=length*(map ? MAP_FIELDS : 1);
            if (variable) payload=length+(extension ? EXT_TYPE_BYTES : 0);
        }
        pending += children;
        if (pos > limit || payload > limit-pos || pending > limit-pos-payload) return -1;
        if (children) {
            if (++depth >= MAX_DEPTH) return -1;
            remaining[depth] = children;
        }
        if (payload > size-pos) return 0;
        pos += (size_t)payload;
    }
    return (int)pos;
}
