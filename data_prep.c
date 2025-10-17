#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <time.h>

#define MAX_FILES 10000
#define MAX_CLASSES 50
#define MAX_PATH_LEN 1024  // increased to avoid truncation warnings

// --------- STRUCTURES ----------
typedef struct {
    char class_name[32];
    char *files[MAX_FILES];
    int count;
} ClassGroup;

// --------- FUNCTION PROTOTYPES ----------
void make_dir(const char *path);
void copy_file(const char *src, const char *dst);
void shuffle(char *arr[], int n);

// --------- MAIN FUNCTION ----------
int main() {
    const char *source_dir = "/home/sabari/Speech/Assg5/Features";
    const char *output_dir = "/home/sabari/Speech/Assg5/Dataset";

    char train_dir[MAX_PATH_LEN], test_dir[MAX_PATH_LEN];

    int written_train_root = snprintf(train_dir, sizeof(train_dir), "%s/train", output_dir);
    int written_test_root  = snprintf(test_dir, sizeof(test_dir), "%s/test", output_dir);

    if (written_train_root < 0 || written_train_root >= sizeof(train_dir) ||
        written_test_root < 0 || written_test_root >= sizeof(test_dir)) {
        fprintf(stderr, " Output path too long — aborting.\n");
        return 1;
    }

    make_dir(output_dir);
    make_dir(train_dir);
    make_dir(test_dir);

    DIR *dir = opendir(source_dir);
    if (!dir) {
        perror("Error opening source directory");
        return 1;
    }

    struct dirent *entry;
    ClassGroup classes[MAX_CLASSES];
    int class_count = 0;

    // Seed RNG for shuffling
    srand((unsigned int) time(NULL));

    // --------- READ FILES AND GROUP BY CLASS ----------
    while ((entry = readdir(dir)) != NULL) {
        if (strstr(entry->d_name, ".mfcc") == NULL)
            continue;

        // Extract class (e.g., pm_6.mfcc → "6")
        char filename[256];
        strcpy(filename, entry->d_name);
        char *dot = strrchr(filename, '.');
        if (!dot) continue;
        *dot = '\0';

        char *underscore = strrchr(filename, '_');
        if (!underscore) continue;
        char cls[32];
        strcpy(cls, underscore + 1);

        // Find or create class group
        int found = 0;
        for (int i = 0; i < class_count; i++) {
            if (strcmp(classes[i].class_name, cls) == 0) {
                classes[i].files[classes[i].count++] = strdup(entry->d_name);
                found = 1;
                break;
            }
        }
        if (!found) {
            strcpy(classes[class_count].class_name, cls);
            classes[class_count].count = 0;
            classes[class_count].files[classes[class_count].count++] = strdup(entry->d_name);
            class_count++;
        }
    }
    closedir(dir);

    // --------- SPLIT AND COPY FILES ----------
    for (int i = 0; i < class_count; i++) {
        ClassGroup *cg = &classes[i];
        shuffle(cg->files, cg->count);

        int split_idx = (int)(0.9 * cg->count);

        char class_train_dir[MAX_PATH_LEN], class_test_dir[MAX_PATH_LEN];
        int written_train = snprintf(class_train_dir, sizeof(class_train_dir), "%s/%s", train_dir, cg->class_name);
        int written_test  = snprintf(class_test_dir, sizeof(class_test_dir), "%s/%s", test_dir, cg->class_name);

        if (written_train < 0 || written_train >= sizeof(class_train_dir) ||
            written_test < 0 || written_test >= sizeof(class_test_dir)) {
            fprintf(stderr, "Path too long for class %s — skipping\n", cg->class_name);
            continue;
        }

        make_dir(class_train_dir);
        make_dir(class_test_dir);

        for (int j = 0; j < cg->count; j++) {
            char src_path[MAX_PATH_LEN], dst_path[MAX_PATH_LEN];
            const char *dest_base = (j < split_idx) ? class_train_dir : class_test_dir;

            int written_src = snprintf(src_path, sizeof(src_path), "%s/%s", source_dir, cg->files[j]);
            int written_dst = snprintf(dst_path, sizeof(dst_path), "%s/%s", dest_base, cg->files[j]);

            if (written_src < 0 || written_src >= sizeof(src_path) ||
                written_dst < 0 || written_dst >= sizeof(dst_path)) {
                fprintf(stderr, "Skipping file (path too long): %s\n", cg->files[j]);
                continue;
            }

            copy_file(src_path, dst_path);
        }

        printf("Class '%s': total=%d → train=%d, test=%d\n",
               cg->class_name, cg->count, split_idx, cg->count - split_idx);
    }

    printf("\nDataset successfully organized into train/test folders!\n");
    return 0;
}

// --------- HELPER FUNCTIONS ----------
void make_dir(const char *path) {
#ifdef _WIN32
    _mkdir(path);
#else
    mkdir(path, 0777);
#endif
}

void copy_file(const char *src, const char *dst) {
    FILE *src_file = fopen(src, "rb");
    if (!src_file) {
        perror("Error opening source file");
        return;
    }
    FILE *dst_file = fopen(dst, "wb");
    if (!dst_file) {
        perror("Error opening destination file");
        fclose(src_file);
        return;
    }

    char buffer[4096];
    size_t bytes;
    while ((bytes = fread(buffer, 1, sizeof(buffer), src_file)) > 0) {
        fwrite(buffer, 1, bytes, dst_file);
    }

    fclose(src_file);
    fclose(dst_file);
}

void shuffle(char *arr[], int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        char *temp = arr[i];
        arr[i] = arr[j];
        arr[j] = temp;
    }
}

