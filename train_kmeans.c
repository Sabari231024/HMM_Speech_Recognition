#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <time.h>
#include <math.h>
#include "readfile.h"

#define MAX_MFCC 100
#define DIM 38
#define INITIAL_CAP 10000

// -------------------- SAVE CENTROIDS --------------------
void save_centroids(const char *filename, double *centroids, int k, int dim) {
    FILE *fp = fopen(filename, "w");
    if (!fp) {
        perror("Failed to open centroid file for writing");
        exit(1);
    }
    for (int i = 0; i < k; i++) {
        for (int d = 0; d < dim; d++) {
            fprintf(fp, "%lf", centroids[i * dim + d]);
            if (d < dim - 1) fprintf(fp, " ");
        }
        fprintf(fp, "\n");
    }
    fclose(fp);
    printf("Centroids saved to %s\n", filename);
}

// -------------------- K-MEANS FUNCTION --------------------
void kmeans_fixed(double *data, int n, int dim, int k, int max_iters, int *labels, double *centroids) {
    if (n <= 0 || k <= 0) {
        fprintf(stderr, "Invalid input to kmeans: n=%d, k=%d\n", n, k);
        exit(1);
    }

    printf("Starting K-means: n=%d, dim=%d, k=%d, max_iters=%d\n", n, dim, k, max_iters);

    srand((unsigned)time(NULL));

    // Initialize labels
    for (int i = 0; i < n; i++) labels[i] = -1;

    // Initialize centroids randomly
    for (int ci = 0; ci < k; ci++) {
        int idx = rand() % n;
        for (int d = 0; d < dim; d++)
            centroids[ci * dim + d] = data[idx * dim + d];
    }

    double *new_centroids = malloc(sizeof(double) * k * dim);
    int *counts = malloc(sizeof(int) * k);
    if (!new_centroids || !counts) {
        fprintf(stderr, "Memory allocation failed in kmeans\n");
        exit(1);
    }

    for (int iter = 0; iter < max_iters; iter++) {
        int changes = 0;

        // Assign step
        for (int i = 0; i < n; i++) {
            double best_dist = INFINITY;
            int best_c = 0;
            for (int ci = 0; ci < k; ci++) {
                double dist = 0;
                for (int d = 0; d < dim; d++) {
                    double diff = data[i * dim + d] - centroids[ci * dim + d];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_c = ci;
                }
            }
            if (labels[i] != best_c) changes++;
            labels[i] = best_c;
        }

        printf("Iteration %d: %d label changes\n", iter+1, changes);
        if (changes == 0) break;

        // Reset centroids
        for (int ci = 0; ci < k; ci++) {
            counts[ci] = 0;
            for (int d = 0; d < dim; d++)
                new_centroids[ci * dim + d] = 0.0;
        }

        // Accumulate
        for (int i = 0; i < n; i++) {
            int c = labels[i];
            counts[c]++;
            for (int d = 0; d < dim; d++)
                new_centroids[c * dim + d] += data[i * dim + d];
        }

        // Update centroids
        for (int ci = 0; ci < k; ci++) {
            if (counts[ci] > 0) {
                for (int d = 0; d < dim; d++)
                    centroids[ci * dim + d] = new_centroids[ci * dim + d] / counts[ci];
            } else {
                // Reinitialize empty cluster
                int idx = rand() % n;
                for (int d = 0; d < dim; d++)
                    centroids[ci * dim + d] = data[idx * dim + d];
                printf("Cluster %d was empty, reinitialized randomly\n", ci);
            }
        }
    }

    free(new_centroids);
    free(counts);

    printf("K-means finished.\n");
}

// -------------------- MAIN FUNCTION --------------------
int main() {
    const char *folder = "Features";
    struct dirent *entry;
    DIR *dir = opendir(folder);
    if (!dir) {
        perror("Unable to open Features directory");
        return 1;
    }

    int capacity = INITIAL_CAP, count = 0;
    double *data = malloc(sizeof(double) * capacity * DIM);
    char **filenames = malloc(sizeof(char *) * capacity);
    if (!data || !filenames) {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }

    double mfcc[MAX_MFCC][DIM];
    char path[512];

    while ((entry = readdir(dir)) != NULL) {
        if (entry->d_name[0] == '.') continue;

        snprintf(path, sizeof(path), "%s/%s", folder, entry->d_name);
        int len = readfile(path, mfcc);
        if (len <= 0) {
            printf("Skipping %s: no frames read\n", entry->d_name);
            continue;
        }
        if (len > MAX_MFCC) len = MAX_MFCC;
        printf("Read %d frames from %s\n", len, entry->d_name);

        for (int f = 0; f < len; f++) {
            if (count >= capacity) {
                capacity *= 2;
                data = realloc(data, sizeof(double) * capacity * DIM);
                filenames = realloc(filenames, sizeof(char*) * capacity);
                if (!data || !filenames) {
                    fprintf(stderr, "Reallocation failed\n");
                    exit(1);
                }
            }
            for (int d = 0; d < DIM; d++)
                data[count * DIM + d] = mfcc[f][d];
            filenames[count++] = strdup(entry->d_name);
        }
    }
    closedir(dir);

    if (count == 0) {
        fprintf(stderr, "No data found in Features.\n");
        return 1;
    }

    int K;
    printf("Enter number of clusters K: ");
    scanf("%d", &K);

    if (K <= 0 || K > count) {
        fprintf(stderr, "Invalid K value: %d (must be >0 and <= %d)\n", K, count);
        return 1;
    }

    int *labels = malloc(sizeof(int) * count);
    double *centroids = malloc(sizeof(double) * K * DIM);
    if (!labels || !centroids) {
        fprintf(stderr, "Memory allocation failed for labels or centroids\n");
        return 1;
    }

    kmeans_fixed(data, count, DIM, K, 200, labels, centroids);
    save_centroids("centroids.txt", centroids, K, DIM);

    // Free memory
    for (int i = 0; i < count; i++) free(filenames[i]);
    free(filenames);
    free(data);
    free(labels);
    free(centroids);

    printf("Training complete.\n");
    return 0;
}

