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

// -------------------- WCSS FUNCTION --------------------
double compute_wcss(const double *data, const double *centroids, const int *labels, int n, int dim, int k) {
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        int c = labels[i];
        double dist = 0.0;
        for (int d = 0; d < dim; ++d) {
            double diff = data[i * dim + d] - centroids[c * dim + d];
            dist += diff * diff;
        }
        total += dist;
    }
    return total;
}

// -------------------- KMEANS FUNCTION --------------------
double kmeans(const double *data, int n, int dim, int k, int max_iters, int *labels) {
    if (n <= 0 || k <= 0) return 0.0;

    double *centroids = malloc(sizeof(double) * k * dim);
    double *new_centroids = malloc(sizeof(double) * k * dim);
    int *counts = malloc(sizeof(int) * k);
    if (!centroids || !new_centroids || !counts) {
        fprintf(stderr, "Memory allocation failed in kmeans\n");
        exit(1);
    }

    srand((unsigned)time(NULL));

    // ---------- K-means++ Initialization ----------
    int first = rand() % n;
    for (int d = 0; d < dim; ++d)
        centroids[0 * dim + d] = data[first * dim + d];

    double *dist_sq = malloc(sizeof(double) * n);
    for (int ci = 1; ci < k; ++ci) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double best_dist = INFINITY;
            for (int cj = 0; cj < ci; ++cj) {
                double dist = 0.0;
                for (int d = 0; d < dim; ++d) {
                    double diff = data[i * dim + d] - centroids[cj * dim + d];
                    dist += diff * diff;
                }
                if (dist < best_dist) best_dist = dist;
            }
            dist_sq[i] = best_dist;
            sum += best_dist;
        }
        double r = ((double)rand() / RAND_MAX) * sum;
        double cumulative = 0.0;
        for (int i = 0; i < n; ++i) {
            cumulative += dist_sq[i];
            if (cumulative >= r) {
                for (int d = 0; d < dim; ++d)
                    centroids[ci * dim + d] = data[i * dim + d];
                break;
            }
        }
    }
    free(dist_sq);

    // ---------- Main Iteration ----------
    for (int i = 0; i < n; ++i)
        labels[i] = -1;

    for (int iter = 0; iter < max_iters; ++iter) {
        int changed = 0;

        // Assign step
        for (int i = 0; i < n; ++i) {
            int best = 0;
            double best_dist = INFINITY;
            for (int ci = 0; ci < k; ++ci) {
                double dist = 0.0;
                for (int d = 0; d < dim; ++d) {
                    double diff = data[i * dim + d] - centroids[ci * dim + d];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best = ci;
                }
            }
            if (labels[i] != best) {
                changed++;
                labels[i] = best;
            }
        }

        if (changed == 0) break;

        // Update step
        for (int ci = 0; ci < k; ++ci) {
            counts[ci] = 0;
            for (int d = 0; d < dim; ++d)
                new_centroids[ci * dim + d] = 0.0;
        }

        for (int i = 0; i < n; ++i) {
            int c = labels[i];
            counts[c]++;
            for (int d = 0; d < dim; ++d)
                new_centroids[c * dim + d] += data[i * dim + d];
        }

        for (int ci = 0; ci < k; ++ci) {
            if (counts[ci] > 0) {
                for (int d = 0; d < dim; ++d)
                    centroids[ci * dim + d] = new_centroids[ci * dim + d] / counts[ci];
            } else {
                // reinitialize empty cluster
                int idx = rand() % n;
                for (int d = 0; d < dim; ++d)
                    centroids[ci * dim + d] = data[idx * dim + d];
            }
        }
    }

    double wcss = compute_wcss(data, centroids, labels, n, dim, k);

    free(centroids);
    free(new_centroids);
    free(counts);
    return wcss;
}


// -------------------- EXPAND MEMORY FUNCTION --------------------
void ensure_capacity(int needed, int *capacity,
                     double **data, char ***filenames, int **frame_index) {
    if (needed <= *capacity) return;
    while (*capacity < needed) *capacity *= 2;

    *data = realloc(*data, sizeof(double) * (*capacity) * DIM);
    *filenames = realloc(*filenames, sizeof(char *) * (*capacity));
    *frame_index = realloc(*frame_index, sizeof(int) * (*capacity));

    if (!*data || !*filenames || !*frame_index) {
        fprintf(stderr, "Realloc failed\n");
        exit(1);
    }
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

    int capacity = INITIAL_CAP;
    int count = 0;

    double *data = malloc(sizeof(double) * capacity * DIM);
    char **filenames = malloc(sizeof(char *) * capacity);
    int *frame_index = malloc(sizeof(int) * capacity);

    if (!data || !filenames || !frame_index) {
        fprintf(stderr, "Initial memory allocation failed\n");
        return 1;
    }

    double mfcc[MAX_MFCC][DIM];
    char path[512];

    // Read MFCC feature files
    while ((entry = readdir(dir)) != NULL) {
        if (entry->d_name[0] == '.')
            continue;

        snprintf(path, sizeof(path), "%s/%s", folder, entry->d_name);
        int len = readfile(path, mfcc);

        if (len <= 0) continue;
        if (len > MAX_MFCC) len = MAX_MFCC;

        for (int f = 0; f < len; f++) {
            ensure_capacity(count + 1, &capacity, &data, &filenames, &frame_index);
            for (int d = 0; d < DIM; d++)
                data[count * DIM + d] = mfcc[f][d];
            filenames[count] = strdup(entry->d_name);
            frame_index[count] = f;
            count++;
        }
    }
    closedir(dir);

    if (count == 0) {
        fprintf(stderr, "No MFCCs found.\n");
        return 1;
    }

    int *labels = malloc(sizeof(int) * count);
    if (!labels) {
        fprintf(stderr, "Label allocation failed\n");
        return 1;
    }

    printf("\nRunning K-means and printing WCSS for K = 1 to 15:\n");
    printf("---------------------------------------------------\n");
    for (int K = 1; K <= 100; K++) {
        double wcss = kmeans(data, count, DIM, K, 200, labels);
        printf("K = %2d → WCSS = %.6f\n", K, wcss);
    }
    printf("---------------------------------------------------\n");

    for (int i = 0; i < count; i++) free(filenames[i]);
    free(filenames);
    free(frame_index);
    free(data);
    free(labels);

    return 0;
}

