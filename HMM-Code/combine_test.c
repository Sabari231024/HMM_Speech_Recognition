#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s output_file input1.seq [input2.seq ...]\n", argv[0]);
        return 1;
    }

    const char *output = argv[1];
    FILE *fp_out = fopen(output, "w");
    if (!fp_out) {
        perror("Cannot open output file");
        return 1;
    }

    for (int i = 2; i < argc; i++) {
        FILE *fp_in = fopen(argv[i], "r");
        if (!fp_in) {
            perror("Cannot open input file");
            continue;
        }

        char line[4096];
        while (fgets(line, sizeof(line), fp_in)) {
            // remove newline if present
            char *nl = line;
            while (*nl) {
                if (*nl == '\n') *nl = '\0';
                nl++;
            }
            fprintf(fp_out, "%s\n", line);
        }

        fclose(fp_in);
    }

    fclose(fp_out);
    printf("Combined %d files into %s\n", argc - 2, output);
    return 0;
}

