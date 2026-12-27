// Spells the names a speech model has never seen: it hears "Omarchy" but writes Omachi, Omarchi, O'Marchy or Omar Chi.
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <stdlib.h>
#include <string.h>
#include "dictate.h"

#define HEARD "\\b(?:[OAU]m+ar?(?:ch(?:i|y|ie|ee|e)|ji|gi)|Omar chi|O(?:h,?)?[ '\u2019]mar?ch(?:i|y|ie|ee))"
static const char *Names[][2] = {
  {HEARD "\\b", "Omarchy"},
  {"\\bOmarchy(?=\\.[a-z])", "omarchy"},                 // omarchy.org
  {"\\bHyp[eo]r?land\\b", "Hyprland"},
};

char *spell_names(const char *text) {
  char *from = strdup(text);
  for (size_t i = 0; i < sizeof Names / sizeof *Names; i++) {
    int error;
    size_t at, size = strlen(from) * 2 + 64;
    char *to = malloc(size);
    pcre2_code *re = pcre2_compile((PCRE2_SPTR)Names[i][0], PCRE2_ZERO_TERMINATED, PCRE2_CASELESS | PCRE2_UTF, &error, &at, NULL);
    if (re && pcre2_substitute(re, (PCRE2_SPTR)from, PCRE2_ZERO_TERMINATED, 0, PCRE2_SUBSTITUTE_GLOBAL, NULL, NULL,
                               (PCRE2_SPTR)Names[i][1], PCRE2_ZERO_TERMINATED, (PCRE2_UCHAR *)to, &size) >= 0) { char *t = from; from = to; to = t; }
    pcre2_code_free(re); free(to);
  }
  return from;
}
