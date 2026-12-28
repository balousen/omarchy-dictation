// dictate-npu.so: the speech model's encoder on an Intel NPU, which is most of the work. dictate loads it when it is installed.
// The first time, OpenVINO compiles the network for this NPU and driver (about 20 seconds) and keeps the result in the cache.
#include <openvino/c/openvino.h>
#include <string.h>

enum { FRAMES = 2000, MELS = 128, WIDTH = 1024 };       // the network takes 20 seconds, no more and no less
static ov_infer_request_t *Request;
static float *In[4], *Out;                              // the sound, and which frames hold any after each halving
static size_t Size[4];

int npu_load(const char *network, const char *cache) {
  ov_core_t *core;
  ov_compiled_model_t *compiled;
  if (ov_core_create(&core) || ov_core_set_property(core, "NPU", ov_property_key_cache_dir, cache) ||
      ov_core_set_property(core, "NPU", "NPU_TURBO", "YES") ||
      ov_core_compile_model_from_file(core, network, "NPU", 0, &compiled) || ov_compiled_model_create_infer_request(compiled, &Request)) return 0;
  ov_tensor_t *t;
  for (int i = 0; i < 4; i++)
    if (ov_infer_request_get_input_tensor_by_index(Request, i, &t) || ov_tensor_data(t, (void **)&In[i]) || ov_tensor_get_size(t, &Size[i])) return 0;
  return !ov_infer_request_get_output_tensor_by_index(Request, 0, &t) && !ov_tensor_data(t, (void **)&Out) &&
         !ov_infer_request_infer(Request);              // the first run takes longer
}

// mel: MELS rows of `frames` values, `valid` of them sound. text: `n` rows of WIDTH for the decoder.
int npu_encode(const float *mel, int frames, int valid, float *text, int n) {
  if (valid > FRAMES) return 0;
  memset(In[0], 0, 4 * Size[0]);
  for (int t = 0; t < valid; t++) for (int m = 0; m < MELS; m++) In[0][t * MELS + m] = mel[m * frames + t];
  for (int i = 1; i < 4; i++) {
    valid = (valid - 1) / 2 + 1;
    for (int t = 0; t < (int)Size[i]; t++) In[i][t] = t < valid;
  }
  if (ov_infer_request_infer(Request)) return 0;
  memcpy(text, Out, 4ul * WIDTH * n);
  return 1;
}
