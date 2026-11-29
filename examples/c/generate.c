/*
 * Runtime level in C: load a ternary GGUF model, ask it a question and stream the answer to the terminal.
 *
 *     generate model.gguf ["question"]
 */
#include "quintrit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call)                                                                         \
    do {                                                                                    \
        int status_ = (call);                                                               \
        if (status_ != QUINTRIT_OK) {                                                       \
            fprintf(stderr, "%s failed: %s (%s)\n", #call, quintrit_status_string(status_), \
                    quintrit_last_error_message());                                         \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

/* Receives pieces of UTF-8 text; return 0 to continue or non-zero to stop the generation. */
static int on_text(const char* text, size_t len, void* user_data) {
    (void)user_data;
    fwrite(text, 1, len, stdout);
    fflush(stdout);
    return 0;
}

int main(int argc, char** argv) {
    static const char* const llama_stops[] = {"###"};
    const char* question = argc > 2 ? argv[2] : "What is ternary computing?";
    quintrit_model_t* model = NULL;
    quintrit_session_t* session = NULL;
    quintrit_model_info_t info;
    quintrit_chat_message_t message;
    quintrit_generate_params_t params;
    quintrit_generate_result_t result;
    char* prompt;
    size_t prompt_len = 0;
    int status;

    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [\"question\"]\n", argv[0]);
        return 2;
    }

    /* Loading transcodes the weights into RAM; it is silent unless QUINTRIT_MODEL_OPEN_VERBOSE is set. */
    CHECK(quintrit_model_open(argv[1], NULL, &model));
    info.struct_size = sizeof info;
    CHECK(quintrit_model_info(model, &info));
    printf("%s model, %u layers, kernel %s, %u threads\n", info.architecture, (unsigned)info.num_layers,
           quintrit_kernel_name(info.kernel), (unsigned)info.num_threads);

    /* The question in the chat format of the model: the first call measures the prompt, the second one writes it. */
    message.role = "user";
    message.content = question;
    status = quintrit_model_format_chat(model, &message, 1, NULL, 0, &prompt_len);
    if (status != QUINTRIT_ERR_BUFFER_TOO_SMALL) {
        CHECK(status);
    }
    prompt = (char*)malloc(prompt_len + 1);
    if (prompt == NULL) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    CHECK(quintrit_model_format_chat(model, &message, 1, prompt, prompt_len + 1, &prompt_len));

    /* A session holds the conversation (KV cache). Greedy decoding is the default and deterministic. */
    CHECK(quintrit_session_create(model, NULL, &session));
    CHECK(quintrit_generate_params_default(&params));
    params.max_tokens = 64;
    /* The other chat formats end a turn with the model's end-of-sequence token; the "llama" format goes on to the
       next turn, which starts with "###". */
    if (strcmp(info.architecture, "llama") == 0) {
        params.stop_sequences = llama_stops;
        params.stop_count = 1;
    }
    result.struct_size = sizeof result;
    CHECK(quintrit_session_generate(session, prompt, prompt_len, &params, on_text, NULL, NULL, 0, NULL, &result));
    printf("\n[%u prompt tokens, %u generated, finish reason %d]\n", (unsigned)result.prompt_tokens,
           (unsigned)result.generated_tokens, (int)result.finish_reason);

    free(prompt);
    quintrit_session_free(session);
    quintrit_model_free(model);
    return 0;
}
