#pragma once
using atomic_t = int;
#define ATOMIC_INIT(value) (value)
inline int atomic_get(atomic_t* value) { return *value; }
inline void atomic_set(atomic_t* target, int value) { *target = value; }
inline void atomic_inc(atomic_t* value) { ++*value; }
inline void atomic_clear(atomic_t* value) { *value = 0; }
inline bool atomic_cas(atomic_t* target, int expected, int value) {
  if (*target != expected) return false;
  *target = value;
  return true;
}
