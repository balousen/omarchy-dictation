// dictate start COMMAND...   record the microphone in the background; COMMAND gets the text as its last argument
// dictate stop | cancel      finish the recording, or throw it away
// dictate toggle COMMAND...  stop when recording, start otherwise
// dictate status             "recording" or "idle"
// dictate file RECORDING...  print the text of raw 16 kHz mono 16-bit recordings
// With DICTATE_LIVE=1, COMMAND runs at every pause with what was said since the last one, instead of once at the end.
// There is no daemon: the models load while you speak, and the program is gone once the text is delivered.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <transcribe.h>
#include <unistd.h>
#include "dictate.h"

enum { RATE = 16000, FRAME = RATE / 100 * 3, LONGEST = RATE * 60 * 30 };
enum { SPOKEN = 6 };                                     // frames of sound that make speech; on silence or a click the model makes words up
static const float SOUND = .003f;                        // -50 dB
static struct transcribe_session *Speech;
static const char *Language;
static volatile sig_atomic_t Signal;
static pid_t Recorder;
static char *Raw;                                        // heard, not yet delivered
static int Delivered;

static void quiet(transcribe_log_level level, const char *message, void *data) {
  (void)data;
  if (level == TRANSCRIBE_LOG_LEVEL_ERROR) fputs(message, stderr);
}

static const char *model(const char *name) {
  static char path[4096];
  const char *dir = getenv("DICTATE_MODELS");
  snprintf(path, sizeof path, "%s/%s", dir ? dir : MODELS, name);
  return path;
}

static int load(void) {
  if (!(Language = getenv("DICTATE_LANGUAGE"))) Language = "en";
  Raw = calloc(1, 1);
  transcribe_log_set(quiet, NULL);
  transcribe_init_backends_default();
  struct transcribe_model_load_params p;
  transcribe_model_load_params_init(&p);
  p.backend = TRANSCRIBE_BACKEND_CPU;
  struct transcribe_session_params session;
  transcribe_session_params_init(&session);
  int cores = sysconf(_SC_NPROCESSORS_ONLN);
  session.n_threads = cores < 6 ? cores : 6;             // more are no faster, and slow it down badly on a busy computer
  int status = transcribe_open(model("speech.gguf"), &p, &session, &Speech);
  if (status) { fprintf(stderr, "dictate: %s: %s\n", model("speech.gguf"), transcribe_status_string(status)); return 0; }
  if (!strcmp(Language, "en")) clean_load(model("cleanup.bin"));         // it only knows English
  return 1;
}

static int runtime(const char *name) {
  char path[4096];
  const char *dir = getenv("XDG_RUNTIME_DIR");
  snprintf(path, sizeof path, "%s/%s", dir ? dir : "/tmp", name);
  return open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
}

static int Lock, Turn = -1;

static void wait_turn(void) {                            // text goes out in the order it was spoken
  if (Turn < 0) flock(Turn = runtime("dictate.turn"), LOCK_EX);
}

static void recorded(void) {                             // from here a new recording may start
  while (waitpid(Recorder, NULL, 0) < 0 && errno == EINTR);
  Recorder = 0;
  wait_turn();
  close(Lock);
}

// Adds what the model hears to Raw.
static void transcribe(const int16_t *sound, int n) {
  struct transcribe_run_params p;
  float *f = malloc(sizeof *f * n);
  for (int i = 0; i < n; i++) f[i] = sound[i] / 32768.f;
  transcribe_run_params_init(&p);
  p.language = Language;
  p.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
  int status = transcribe_run(Speech, f, n, &p);
  free(f);
  if (status && status != TRANSCRIBE_ERR_OUTPUT_TRUNCATED) { fprintf(stderr, "dictate: %s\n", transcribe_status_string(status)); return; }
  const char *t = transcribe_full_text(Speech);
  while (*t == ' ') t++;
  size_t used = strlen(Raw);
  if (*t) Raw = realloc(Raw, used + strlen(t) + 2), sprintf(Raw + used, "%s%s", used ? " " : "", t);
}

// Writes Raw out the way people type and hands it to the command, or prints it.
static void deliver(char **command) {
  if (!*Raw) return;
  char *t = spell_names(Raw), *line;
  if (!strcmp(Language, "en")) t = format_numbers(clean(t));
  if (asprintf(&line, "%s%s", Delivered++ ? " " : "", t) < 0) exit(1);
  *Raw = 0;
  if (!command) { fputs(line, stdout); return; }
  int args = 0;
  while (command[args]) args++;
  char *run[args + 2];
  memcpy(run, command, sizeof *run * args);
  run[args] = line; run[args + 1] = NULL;
  wait_turn();
  pid_t pid = fork();
  if (!pid) { signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL); execvp(*run, run); perror(*run); _exit(127); }
  while (waitpid(pid, NULL, 0) < 0 && errno == EINTR);
}

// Reads sound until it ends. Long dictations are transcribed at pauses along the way, so there is little left to do at the end.
static void listen_to(int fd, char **command) {
  const char *set = getenv("DICTATE_LIVE");
  int live = set && !strcmp(set, "1"), least = live ? RATE : 20 * RATE, pause = live ? RATE * 7 / 10 : RATE / 2;
  size_t size = 1 << 20, used = 0;                       // bytes
  int from = 0, at = 0, quiet = 0, spoken = 0;           // samples: the untranscribed part, how far we looked, the pause so far
  float loudest = 0;
  char *b = malloc(size);
  int16_t *s;
  for (ssize_t got; (got = read(fd, b + used, size - used)) > 0 || (got < 0 && errno == EINTR);) {
    if (got < 0) continue;
    if ((used += got) == size) b = realloc(b, size *= 2);
    for (s = (int16_t *)b; at + FRAME <= (int)(used / 2); at += FRAME) {
      float sum = 0;
      for (int i = at; i < at + FRAME; i++) sum += (float)s[i] * s[i];
      sum = sqrtf(sum / FRAME) / 32768;
      if (sum > loudest) loudest = sum;
      spoken += sum > SOUND;
      quiet = sum < loudest / 10 ? quiet + FRAME : 0;
      if (quiet < pause || at - from < least || spoken < SPOKEN || Signal == SIGTERM) continue;
      transcribe(s + from, at - quiet / 2 - from);
      from = at - quiet / 2; quiet = spoken = 0; loudest = 0;
      if (live) deliver(command);
    }
    if (used >= 2ul * LONGEST && Recorder) kill(Recorder, SIGTERM);
  }
  s = (int16_t *)b;
  if (command) recorded();
  if (Signal != SIGTERM && spoken >= SPOKEN) transcribe(s + from, used / 2 - from);
  if (Signal != SIGTERM) deliver(command);
  free(b);
}

static void finish(int signal) {                         // the recorder ends, and listen_to() with it
  Signal = signal;
  if (Recorder) kill(Recorder, SIGTERM);
}

static void record(char **command) {
  int pipe[2];
  if (pipe2(pipe, O_CLOEXEC)) exit(1);
  fcntl(pipe[1], F_SETPIPE_SZ, 1 << 20);                 // half a minute of sound, for a slow first load of the models
  if (!(Recorder = fork())) {
    sigset_t none;
    sigemptyset(&none);
    sigprocmask(SIG_SETMASK, &none, NULL);
    dup2(pipe[1], 1);
    execlp("pw-record", "pw-record", "--raw", "--rate=16000", "--channels=1", "--format=s16", "--latency=20ms", "--media-role=Communication",
           "--properties={ node.name = dictate, application.name = Dictation }", "-", NULL);
    _exit(127);
  }
  close(pipe[1]);
  struct sigaction act = {.sa_handler = finish};
  sigset_t none;
  sigaction(SIGINT, &act, NULL); sigaction(SIGTERM, &act, NULL);
  sigemptyset(&none);
  sigprocmask(SIG_SETMASK, &none, NULL);

  if (!load()) { kill(Recorder, SIGTERM); exit(1); }
  listen_to(pipe[0], command);
  exit(0);
}

int main(int argc, char **argv) {
  const char *verb = argc > 1 ? argv[1] : "";
  if (!strcmp(verb, "file")) {
    if (!load()) return 1;
    for (int i = 2; i < argc; i++) {
      int fd = open(argv[i], O_RDONLY);
      if (fd < 0) return perror(argv[i]), 1;
      listen_to(fd, NULL);
      putchar('\n');
      Delivered = 0;
      close(fd);
    }
    return 0;
  }
  int pid = 0;
  Lock = runtime("dictate.lock");
  int recording = flock(Lock, LOCK_EX | LOCK_NB) != 0;   // the recording holds the lock, so a crash can't leave one behind
  if (recording && pread(Lock, &pid, sizeof pid, 0) != sizeof pid) return 1;
  if (!strcmp(verb, "status")) return puts(recording ? "recording" : "idle"), 0;
  int start = !strcmp(verb, "start"), toggle = !strcmp(verb, "toggle"), cancel = !strcmp(verb, "cancel");
  if ((!start && !toggle && !cancel && strcmp(verb, "stop")) || ((start || toggle) && argc < 3)) {
    fputs("Usage: dictate start|toggle COMMAND... | stop | cancel | status | file RECORDING...\n", stderr);
    return 2;
  }
  if (recording && start) return 0;
  if (recording) return kill(pid, cancel ? SIGTERM : SIGINT) || flock(Lock, LOCK_EX);   // back once a new recording can start
  if (!start && !toggle) return 0;
  if (access(model("speech.gguf"), R_OK)) { fprintf(stderr, "dictate: %s: %s\n", model("speech.gguf"), strerror(errno)); return 1; }
  sigset_t both;
  sigemptyset(&both); sigaddset(&both, SIGINT); sigaddset(&both, SIGTERM);
  sigprocmask(SIG_BLOCK, &both, NULL);                   // a stop that comes at once waits until the recorder runs
  if ((pid = fork())) return pwrite(Lock, &pid, sizeof pid, 0) != sizeof pid;
  setsid();
  record(argv + 2);
}
