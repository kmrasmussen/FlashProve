#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <sys/resource.h>

typedef struct {
  int      m_rc;
  unsigned m_cs_sz:16;
  unsigned m_other:8;
  unsigned m_tag:8;
} lean_object;

typedef struct {
  lean_object   m_header;
  lean_object * m_objs[];
} lean_ctor_object;

static inline lean_object * lean_box(size_t n) {
  return (lean_object*)((n << 1) | 1);
}

static inline void lean_dec_ref(lean_object * o) {
  extern void lean_dec_ref_cold(lean_object * o);
  if (o->m_rc > 1) {
    o->m_rc--;
  } else if (o->m_rc != 0) {
    lean_dec_ref_cold(o);
  }
}

char ** lean_setup_args(int argc, char ** argv);
void lean_initialize_runtime_module(void);
void lean_set_panic_messages(bool flag);
void lean_io_mark_end_initialization(void);
void lean_internal_set_thread_stack_size(size_t sz);
void lean_init_task_manager(void);
void lean_finalize_task_manager(void);
lean_object * lean_mk_string(char const * s);
void lean_io_result_show_error(lean_object * r);

lean_object * initialize_verifiableInference_Johnson_PVR_StandaloneMain(uint8_t builtin);
lean_object * pv_cons(lean_object * h, lean_object * t);
lean_object * pv_standalone_main(lean_object * args);

int __wrap_main(int argc, char ** argv) {
  lean_object * in;
  lean_object * res;
  argv = lean_setup_args(argc, argv);
  {
    struct rlimit rl;
    if (getrlimit(RLIMIT_STACK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur > 0x20000) {
      lean_internal_set_thread_stack_size((size_t)(rl.rlim_cur - 0x20000));
    }
  }
  lean_initialize_runtime_module();
  lean_set_panic_messages(false);
  res = initialize_verifiableInference_Johnson_PVR_StandaloneMain(1 /* builtin */);
  lean_set_panic_messages(true);
  lean_io_mark_end_initialization();
  if (res->m_tag == 0) {
    lean_dec_ref(res);
    lean_init_task_manager();
    in = lean_box(0);
    int i = argc;
    while (i > 1) {
      i--;
      in = pv_cons(lean_mk_string(argv[i]), in);
    }
    res = pv_standalone_main(in);
  }
  lean_finalize_task_manager();
  if (res->m_tag == 0) {
    lean_object * val = ((lean_ctor_object *)res)->m_objs[0];
    int ret = (int)(unsigned)((size_t)val >> 1);
    lean_dec_ref(res);
    return ret;
  } else {
    lean_io_result_show_error(res);
    lean_dec_ref(res);
    return 1;
  }
}
