#include "test_common.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "test_prefill_qsa.hpp"

void test_prefill_qsa_gdn_v4() {
    extensa::tests::run_prefill_qsa_gdn_v4_suite();
}
#endif
