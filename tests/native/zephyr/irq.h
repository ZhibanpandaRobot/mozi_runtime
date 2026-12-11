#pragma once
inline unsigned irq_lock() { return 0; }
inline void irq_unlock(unsigned) {}
