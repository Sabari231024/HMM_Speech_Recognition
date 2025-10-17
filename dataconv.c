#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <math.h>
#include "readfile.h"

#define MAX_MFCC 100
#define DIM 38
#define MAX_PATH 1024

// -------------------- LOAD CENTROIDS --------------------
int load_centroids(const char *filename, double **centroids, int *k) {
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        perror("Failed to open centroids.txt");
        return 0;
    }

    int capacity = 100;
    *centroids = malloc(sizeof(double) * DIM * capacity);
    if (!*centroids) {
        fprintf(stderr, "Memory allocation failed for centroids\n");
        fclose(fp);
        return 0;
    }

    int count = 0;
    while (1) {
        double tmp[DIM];
        int ret = fscanf(fp, "%lf", &tmp[0]);
        if (ret != 1) break;
        for (int d = 1; d < DIM; d++) {
            if (fscanf(fp, "%lf", &tmp[d]) != 1) break;
        }

        if (count >= capacity) {
            capacity *= 2;
            *centroids = realloc(*centroids, sizeof(double) * DIM * capacity);
            if (!*centroids) {
                fprintf(stderr, "Realloc failed for centroids\n");
                fclose(fp);
                return 0;
            }
        }

        for (int d = 0; d < DIM; d++)
            (*centroids)[count * DIM + d] = tmp[d];
        count++;
    }

    fclose(fp);
    *k = count;
    return 1;
}

// -------------------- FIND NEAREST CLUSTER --------------------
int nearest_cluster(double *centroids, int k, double *vec) {
    double best = INFINITY;
    int best_idx = 0;
    for (int i = 0; i < k; i++) {
        double dist = 0;
        for (int d = 0; d < DIM; d++) {
            double diff = vec[d] - centroids[i * DIM + d];
            dist += diff * diff;
        }
        if (dist < best) {
            best = dist;
            best_idx = i;
        }
    }
    return best_idx;
}

// -------------------- PROCESS A SET (train/test) --------------------
void process_set(const char *set_path, double *centroids, int k) {
    DIR *dir = opendir(set_path);
    if (!dir) {
        perror("Failed to open dataset folder");
        return;
    }

    struct dirent *class_entry;
    while ((class_entry = readdir(dir)) != NULL) {
        if (class_entry->d_name[0] == '.') continue;

        char class_path[MAX_PATH];
        int n = snprintf(class_path, sizeof(class_path), "%s/%s", set_path, class_entry->d_name);
        if (n < 0 || n >= MAX_PATH) {
            fprintf(stderr, "Class path too long, skipping: %s/%s\n", set_path, class_entry->d_name);
            continue;
        }

        DIR *class_dir = opendir(class_path);
        if (!class_dir) {
            perror("Failed to open class folder");
            continue;
        }

        char out_file[MAX_PATH];
        n = snprintf(out_file, sizeof(out_file), "%s_%s.seq",
                     strrchr(set_path, '/') ? strrchr(set_path, '/') + 1 : set_path,
                     class_entry->d_name);
        if (n < 0 || n >= MAX_PATH) {
            fprintf(stderr, "Output path too long, skipping: %s\n", out_file);
            closedir(class_dir);
            continue;
        }

        FILE *fp_out = fopen(out_file, "w");
        if (!fp_out) {
            perror("Failed to open output file");
            closedir(class_dir);
            continue;
        }

        struct dirent *mfcc_entry;
        double mfcc[MAX_MFCC][DIM];
        char file_path[MAX_PATH];

        while ((mfcc_entry = readdir(class_dir)) != NULL) {
            if (mfcc_entry->d_name[0] == '.') continue;

            n = snprintf(file_path, sizeof(file_path), "%s/%s", class_path, mfcc_entry->d_name);
            if (n < 0 || n >= MAX_PATH) {
                fprintf(stderr, "MFCC file path too long, skipping: %s/%s\n", class_path, mfcc_entry->d_name);
                continue;
            }

            int len = readfile(file_path, mfcc);
            if (len <= 0) continue;
            if (len > MAX_MFCC) len = MAX_MFCC;

            // Write a single line per MFCC file
            for (int f = 0; f < len; f++) {
                int idx = nearest_cluster(centroids, k, mfcc[f]);
                fprintf(fp_out, "%d", idx);
                if (f < len - 1) fprintf(fp_out, " "); // space between frames
            }
            fprintf(fp_out, "\n"); // end of sequence for this MFCC file
        }

        fclose(fp_out);
        closedir(class_dir);
        printf("Saved %s\n", out_file);
    }

    closedir(dir);
}

// -------------------- MAIN --------------------
int main() {
    double *centroids = NULL;
    int k = 0;

    if (!load_centroids("centroids.txt", &centroids, &k)) {
        return 1;
    }

    printf("Loaded %d centroids\n", k);

    process_set("Dataset/train", centroids, k);
    process_set("Dataset/test", centroids, k);

    free(centroids);
    printf("Processing complete.\n");
    return 0;
}

