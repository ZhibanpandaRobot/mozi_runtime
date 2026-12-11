#pragma once
#include <cstdint>
struct k_mutex {};
struct k_sem {};
struct k_thread {};
#define K_FOREVER 0
#define K_NO_WAIT 0
#define K_USEC(value) (value)
#define K_THREAD_STACK_DEFINE(name, size) char name[size]
#define K_THREAD_STACK_SIZEOF(name) sizeof(name)
inline void k_mutex_init(k_mutex*) {}
inline k_mutex* fakeBusyMutex = nullptr;
inline int k_mutex_lock(k_mutex* mutex, int) { return mutex == fakeBusyMutex ? -16 : 0; }
inline void k_mutex_unlock(k_mutex*) {}
inline void k_sem_init(k_sem*, int, int) {}
inline void k_sem_give(k_sem*) {}
inline int k_sem_take(k_sem*, int) { return -11; }  // -EAGAIN: timed out
inline int k_sem_count_get(k_sem*) { return 0; }
inline void k_sleep(uint32_t) {}
inline void k_msleep(uint32_t) {}
#ifdef MOZI_REAL_BRIDGE_TEST
using k_tid_t = k_thread*;
using k_thread_stack_t = char;
inline unsigned fakeThreadCreations = 0;
#define K_MSEC(value) (value)
inline uint32_t k_uptime_get_32() { return ++fakeTime; }
inline void k_yield() {}
inline k_thread_stack_t* k_thread_stack_alloc(unsigned size, int) { return new char[size]; }
template<class... Args> k_tid_t k_thread_create(k_thread* thread, Args...) {
  ++fakeThreadCreations;
  return thread;
}
inline void k_thread_name_set(k_tid_t, const char*) {}
#else
template<class... Args> void k_thread_create(Args...) {}
#endif
