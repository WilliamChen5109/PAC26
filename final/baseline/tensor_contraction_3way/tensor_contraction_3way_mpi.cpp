// tensor_contraction_3way_opt.cpp
// Optimized 3-tensor contraction with proper memory layout for cache efficiency
// Key optimization: Reorder dimensions before contraction to ensure inner loops are contiguous

#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <fstream>

using namespace std;

#ifdef DEBUG
#define DEBUG_PRINT(x) x
#else
#define DEBUG_PRINT(x)
#endif

// 写入张量数据到文件
void write_tensor_to_file(const string& filename, const vector<double>& data)
{
    ofstream file(filename, ios::binary);
    if (!file.is_open()) {
        cerr << "Error: Cannot open file " << filename << " for writing" << endl;
        return;
    }
    file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(double));
    file.close();
}

/*****************************************************************************/
/************************* Layout Transformation ****************************/
/* Transform tensor layout so that contracted dimensions become contiguous   */
/*****************************************************************************/

// B[s,u,q_local] -> B_reorder[q_local,s,u] where u is contiguous
// Input B[s,u,q_local]: index = si*u*q_local + ui*q_local + qi
// Output B_reorder[q_local,s,u]: index = qi*s*u + si*u + ui
void reorder_B_for_u_contraction(const double* B, double* B_reorder, int s, int u, int q_local)
{
#pragma omp parallel for collapse(3)
    for (int qi = 0; qi < q_local; ++qi) {
        for (int si = 0; si < s; ++si) {
            for (int ui = 0; ui < u; ++ui) {
                // B[si, ui, qi] -> B_reorder[qi, si, ui]
                size_t src_idx = si * u * q_local + ui * q_local + qi;
                size_t dst_idx = qi * s * u + si * u + ui;
                B_reorder[dst_idx] = B[src_idx];
            }
        }
    }
}

// C[t,u,r] -> C_reorder[r,t,u] where u is contiguous
// Input C[t,u,r]: index = ti*u*r + ui*r + ri
// Output C_reorder[r,t,u]: index = ri*t*u + ti*u + ui
void reorder_C_for_u_contraction(const double* C, double* C_reorder, int t, int u, int r)
{
#pragma omp parallel for collapse(3)
    for (int ri = 0; ri < r; ++ri) {
        for (int ti = 0; ti < t; ++ti) {
            for (int ui = 0; ui < u; ++ui) {
                // C[ti, ui, ri] -> C_reorder[ri, ti, ui]
                size_t src_idx = ti * u * r + ui * r + ri;
                size_t dst_idx = ri * t * u + ti * u + ui;
                C_reorder[dst_idx] = C[src_idx];
            }
        }
    }
}

// D[q_local,s,t,r] -> D_reorder[qi,ri,s,t] where s,t are contiguous
// Input D[q_local,s,t,r]: index = qi*s*t*r + si*t*r + ti*r + ri
// Output D_reorder[qi,ri,s,t]: index = ((qi * r + ri) * s + si) * t + ti
// For fixed qi,ri: s,t dimensions are contiguous (stride=1 innermost)
void reorder_D_for_st_contraction(const double* D, double* D_reorder, int q_local, int s, int t, int r)
{
#pragma omp parallel for collapse(4)
    for (int qi = 0; qi < q_local; ++qi) {
        for (int ri = 0; ri < r; ++ri) {
            for (int si = 0; si < s; ++si) {
                for (int ti = 0; ti < t; ++ti) {
                    // D[qi, si, ti, ri] -> D_reorder[qi, ri, si, ti]
                    size_t src_idx = ((qi * s + si) * t + ti) * r + ri;
                    size_t dst_idx = ((qi * r + ri) * s + si) * t + ti;
                    D_reorder[dst_idx] = D[src_idx];
                }
            }
        }
    }
}

// A[s,t,p_local] -> A_reorder[p_local, s, t]
// Input A[s,t,p_local]: index = si*t*p_local + ti*p_local + pi
// Output A_reorder[p_local, s, t]: index = (pi * s + si) * t + ti
void reorder_A_for_st_contraction(const double* A, double* A_reorder, int s, int t, int p_local)
{
// Output layout: [p_local, s, t] where p_local is the outermost dimension
// Index: (pi * s + si) * t + ti

// 将 pi 放在最外层循环，使得对 A_reorder 的写入是连续的
#pragma omp parallel for collapse(3)
    for (int pi = 0; pi < p_local; ++pi) {
        for (int si = 0; si < s; ++si) {
            for (int ti = 0; ti < t; ++ti) {
                // A[si, ti, pi] -> A_reorder[pi, si, ti]
                size_t src_idx = si * t * p_local + ti * p_local + pi;
                size_t dst_idx = (pi * s + si) * t + ti;
                A_reorder[dst_idx] = A[src_idx];
            }
        }
    }
}

/*****************************************************************************/
/************************* 3-Tensor Contraction with Optimized Layout ********/
/* Testcase1: A[s,t,p] x B[s,u,q] x C[t,u,r] -> (p,q,r)                       */
// p = 4000, q = 4000, t = 4000, u = 4000, s = 4, r = 4;
/*****************************************************************************/
void tensor_contract_3way_tc1_opt(vector<double>& A_local,  // input: A [s * t * p_local]
                                  vector<double>& B_local,  // input: B [s * u * q_local]
                                  vector<double>& C_full,  // input: C [t * u * r]
                                  vector<double>& D_buff,  // workspace
                                  vector<double>& C_local_out,  // output: [p_local * q * r]
                                  vector<double>& D_full,  // workspace: full D after Alltoallv
                                  MPI_Comm comm, int s, int t, int u, int p, int q, int r, int p_local, int q_local,
                                  int rank, int size)
{
    DEBUG_PRINT(cout << "rank " << rank << " tc1: === START ===" << endl);

    // Broadcast C_full from rank 0 to all ranks
    DEBUG_PRINT(cout << "rank " << rank << " tc1: Broadcasting C_full[" << p << "," << q << "," << r << "]" << endl);
    MPI_Bcast(C_full.data(), t * u * r, MPI_DOUBLE, 0, comm);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: C_full broadcast done" << endl);

    // Allocate reordered buffers
    // B_reorder[q_local, s, u] - u is contiguous
    vector<double> B_reorder(q_local * s * u);
    // C_reorder[r, t, u] - u is contiguous
    vector<double> C_reorder(r * t * u);
    // D_reorder[s, t, q_local, r] - s,t are contiguous
    vector<double> D_reorder(s * t * q_local * r);
    // A_reorder[t, p_local, s] - s is contiguous
    vector<double> A_reorder(t * p_local * s);

    DEBUG_PRINT(cout << "rank " << rank << " tc1: [1/6] Reordering B for u-contiguous" << endl);
    reorder_B_for_u_contraction(B_local.data(), B_reorder.data(), s, u, q_local);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [1/6] B reorder done" << endl);

    DEBUG_PRINT(cout << "rank " << rank << " tc1: [2/6] Reordering C for u-contiguous" << endl);
    reorder_C_for_u_contraction(C_full.data(), C_reorder.data(), t, u, r);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [2/6] C reorder done" << endl);

    // Step 1: Contract B and C over u -> D[q_local, s, t, r]
    // D[qi, si, ti, ri] = sum_ui B_reorder[qi, si, ui] * C_reorder[ri, ti, ui]
    // With reordered layouts, u is innermost and contiguous!
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [3/6] Contracting B*C over u (optimized)" << endl);
    size_t d_size = q_local * s * t * r;
    D_buff.resize(d_size);

#pragma omp parallel for collapse(4)
    for (int qi = 0; qi < q_local; ++qi) {
        for (int si = 0; si < s; ++si) {
            for (int ti = 0; ti < t; ++ti) {
                for (int ri = 0; ri < r; ++ri) {
                    double sum = 0.0;
                    // B_reorder[qi, si, ui] is contiguous in ui
                    // C_reorder[ri, ti, ui] is contiguous in ui
                    const double* B_row = &B_reorder[qi * s * u + si * u];
                    const double* C_row = &C_reorder[ri * t * u + ti * u];
                    for (int ui = 0; ui < u; ++ui) {
                        sum += B_row[ui] * C_row[ui];
                    }
                    // D_buff[qi, si, ti, ri]
                    D_buff[((qi * s + si) * t + ti) * r + ri] = sum;
                }
            }
        }
    }
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [3/6] B*C contraction done" << endl);

    // Alltoallv for D
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [4/6] Alltoallv D blocks" << endl);
    D_full.resize(q * s * t * r);
    vector<int> sendcounts(size), sdispls(size), recvcounts(size), rdispls(size);

    for (int i = 0; i < size; ++i) {
        sendcounts[i] = q_local * s * t * r;
        sdispls[i] = 0;
        recvcounts[i] = q_local * s * t * r;
        rdispls[i] = i * q_local * s * t * r;
    }

    MPI_Alltoallv(D_buff.data(), sendcounts.data(), sdispls.data(), MPI_DOUBLE, D_full.data(), recvcounts.data(),
                  rdispls.data(), MPI_DOUBLE, comm);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [4/6] Alltoallv done" << endl);

    // Reorder D_full for s,t contiguous access
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [5/6] Reordering D for s,t-contiguous" << endl);
    vector<double> D_full_reorder(s * t * q * r);
    reorder_D_for_st_contraction(D_full.data(), D_full_reorder.data(), q, s, t, r);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [5/6] D reorder done" << endl);

    // Reorder A for s,t contiguous access
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [5/6] Reordering A for s,t-contiguous" << endl);
    reorder_A_for_st_contraction(A_local.data(), A_reorder.data(), s, t, p_local);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [5/6] A reorder done" << endl);

    // Step 2: Contract D and A over s and t -> C_local_out[p_local, q, r]
    // D_full_reorder[qi,ri,s,t] with s,t contiguous
    // A_reorder[pi, si, ti] with s,t contiguous
    // C[pi, qi, ri] = sum_si,ti D[si, ti, qi, ri] * A[ti, pi, si]
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [6/6] Contracting D*A over s,t (optimized)" << endl);

#pragma omp parallel for collapse(3)
    for (int pi = 0; pi < p_local; ++pi) {
        for (int qi = 0; qi < q; ++qi) {
            for (int ri = 0; ri < r; ++ri) {
                double sum = 0.0;
                for (int si = 0; si < s; ++si) {
                    for (int ti = 0; ti < t; ++ti) {
                        // D_full_reorder[qi, ri, si, ti]
                        size_t d_idx = ((qi * r + ri) * s + si) * t + ti;
                        // A_reorder[pi, si, ti]
                        size_t a_idx = (pi * s + si) * t + ti;
                        sum += D_full_reorder[d_idx] * A_reorder[a_idx];
                    }
                }
                C_local_out[(pi * q + qi) * r + ri] = sum;
            }
        }
    }
    DEBUG_PRINT(cout << "rank " << rank << " tc1: [6/6] D*A contraction done" << endl);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: === DONE ===" << endl);
}

/*****************************************************************************/
/************************* 3-Tensor Contraction with Optimized Layout ********/
/* Testcase2: A[s,p,t] x B[t,q,u] x C[u,r,s] -> (p,q,r)                       */
// p = 8000, q = 4000, u = 4000, s = 8000, t = 2, r = 2;
/*****************************************************************************/
void tensor_contract_3way_tc2_opt(vector<double>& A_local,  // input: A [s * p_local * t]
                                  vector<double>& B_local,  // input: B [t * q_local * u]
                                  vector<double>& C_full,  // input: C [u * r * s]
                                  vector<double>& E_buff,  // workspace
                                  vector<double>& C_local_out,  // output: [p_local * q * r]
                                  vector<double>& E_full,  // workspace: full E after Alltoallv
                                  MPI_Comm comm, int s, int p, int t, int q, int u, int r, int p_local, int q_local,
                                  int rank, int size)
{
    // Allocate reordered buffers
    // For tc2: E[ti, qi, ri, si] = sum_ui B[ti, qi, ui] * C[ui, ri, si]
    // B is [t, q_local, u], C is [u, r, s]
    // We need u contiguous for the contraction

    DEBUG_PRINT(cout << "rank " << rank << " tc2: === START ===" << endl);

    // Broadcast C_full from rank 0 to all ranks
    DEBUG_PRINT(cout << "rank " << rank << " tc2: Broadcasting C_full[" << p << "," << q << "," << r << "]" << endl);
    MPI_Bcast(C_full.data(), u * r * s, MPI_DOUBLE, 0, comm);
    DEBUG_PRINT(cout << "rank " << rank << " tc2: C_full broadcast done" << endl);

    // B_reorder[t, q_local, u] - u contiguous
    vector<double> B_reorder = B_local;
    // C_reorder[s, r, u] - u contiguous
    vector<double> C_reorder(s * r * u);

    DEBUG_PRINT(cout << "rank " << rank << " tc2: [3/6] C reorder " << endl);
// C[u, r, s]: index = ui*r*s + ri*s + si -> C_reorder[si, ri, ui]
#pragma omp parallel for collapse(3)
    for (int si = 0; si < s; ++si) {
        for (int ri = 0; ri < r; ++ri) {
            for (int ui = 0; ui < u; ++ui) {
                size_t src_idx = ui * r * s + ri * s + si;
                size_t dst_idx = si * r * u + ri * u + ui;
                C_reorder[dst_idx] = C_full[src_idx];
            }
        }
    }
    DEBUG_PRINT(cout << "rank " << rank << " tc2: [3/6] C reorder done" << endl);

    // Step 1: Contract B and C over u -> E[q_local, t, r, s]
    // E[qi, ti, ri, si] = sum_ui B_reorder[qi, ti, ui] * C_reorder[si, ri, ui]
    DEBUG_PRINT(cout << "rank " << rank << " tc2: Contracting B*C over u (optimized)" << endl);
    size_t e_size = q_local * t * r * s;
    E_buff.resize(e_size);

#pragma omp parallel for collapse(4)
    for (int qi = 0; qi < q_local; ++qi) {
        for (int ti = 0; ti < t; ++ti) {
            for (int ri = 0; ri < r; ++ri) {
                for (int si = 0; si < s; ++si) {
                    double sum = 0.0;
                    const double* B_row = &B_reorder[ti * q_local * u + qi * u];
                    const double* C_row = &C_reorder[si * r * u + ri * u];
                    for (int ui = 0; ui < u; ++ui) {
                        sum += B_row[ui] * C_row[ui];
                    }
                    E_buff[((qi * t + ti) * r + ri) * s + si] = sum;
                }
            }
        }
    }
    DEBUG_PRINT(cout << "rank " << rank << " tc2: [3/6] B*C contraction done" << endl);

    // Alltoallv for E
    DEBUG_PRINT(cout << "rank " << rank << " tc2: [4/6] Alltoallv E blocks" << endl);
    E_full.resize(q * t * r * s);
    vector<int> sendcounts(size), sdispls(size), recvcounts(size), rdispls(size);

    for (int i = 0; i < size; ++i) {
        sendcounts[i] = q_local * t * r * s;
        sdispls[i] = 0;
        recvcounts[i] = q_local * t * r * s;
        rdispls[i] = i * q_local * t * r * s;
    }

    MPI_Alltoallv(E_buff.data(), sendcounts.data(), sdispls.data(), MPI_DOUBLE, E_full.data(), recvcounts.data(),
                  rdispls.data(), MPI_DOUBLE, comm);

    // Reorder E for better access in step 3 (s,t contiguous)
    // E_full is [q, t, r, s], we want [t, q, r, s] for cache efficiency
    // DEBUG_PRINT(cout << "rank " << rank << " tc2: Reordering E" << endl);
    vector<double> E_full_reorder = E_full;

    // Reorder A for s,t contiguous access
    // A[s, p_local, t]: index = si*p_local*t + pi*t + ti
    // We need A_reorder where s is innermost for contraction
    // Target: [p_local, t, s] with s contiguous
    DEBUG_PRINT(cout << "rank " << rank << " tc2: [5/6] Reordering A for s,t-contiguous" << endl);
    vector<double> A_reorder(p_local * t * s);
#pragma omp parallel for collapse(3)
    for (int pi = 0; pi < p_local; ++pi) {
        for (int ti = 0; ti < t; ++ti) {
            for (int si = 0; si < s; ++si) {
                // A[si, pi, ti] -> A_reorder[pi, ti, si]
                size_t src_idx = si * p_local * t + pi * t + ti;
                size_t dst_idx = pi * t * s + ti * s + si;
                A_reorder[dst_idx] = A_local[src_idx];
            }
        }
    }

    // Step 2: Contract E and A over s and t -> C_local_out[p_local, q, r]
    // E_full_reorder[qi, ti, ri, si] with s contiguous (t is stride s)
    // A_reorder[pi, ti, si] with s innermost
    // C[pi, qi, ri] = sum_si,ti E[ti, qi, ri, si] * A[pi, ti, si]
    DEBUG_PRINT(cout << "rank " << rank << " tc2: [6/6] Contracting E*A over s,t (optimized)" << endl);

#pragma omp parallel for collapse(3)
    for (int pi = 0; pi < p_local; ++pi) {
        for (int qi = 0; qi < q; ++qi) {
            for (int ri = 0; ri < r; ++ri) {
                double sum = 0.0;
                for (int ti = 0; ti < t; ++ti) {
                    // E_full_reorder[ti, qi, ri, si] - s is innermost
                    const double* E_slice = &E_full_reorder[((qi * t + ti) * r + ri) * s];
                    const double* A_slice = &A_reorder[pi * t * s + ti * s];
                    for (int si = 0; si < s; ++si) {
                        sum += E_slice[si] * A_slice[si];
                    }
                }
                C_local_out[(pi * q + qi) * r + ri] = sum;
            }
        }
    }
    DEBUG_PRINT(cout << "rank " << rank << " tc2: [6/6] E*A contraction done" << endl);
    DEBUG_PRINT(cout << "rank " << rank << " tc2: === DONE ===" << endl);
}

// ========================
// Test Case 1: (s,t,p) x (s,u,q) x (t,u,r) -> (p,q,r)
// A[s,t,p], B[s,u,q], C[t,u,r] -> output[p,q,r]
// p=q=t=u=4000, s=r=4
// Distribution: A along p, B along q, C replicated
// Algorithm: B*C over u, then D*A over s,t with Alltoallv exchange
// ========================
void testcase1(MPI_Comm comm, const string& data_dir)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int p = 4000, q = 4000, t = 4000, u = 4000, s = 4, r = 4;

    const int p_local = p / size;
    const int q_local = q / size;

    if (rank == 0) {
        cout << "\nTest Case 1: (s,t,p) x (s,u,q) x (t,u,r) -> (p,q,r)"
             << ", shapes: (" << s << "," << t << "," << p << ") x (" << s << "," << u << "," << q << ") x (" << t
             << "," << u << "," << r << ") -> (" << p << "," << q << "," << r << ")\n";
        cout << "Optimization: Reorder layouts for contiguous inner loops\n";
    }

    vector<double> A_local(s * t * p_local);
    vector<double> B_local(s * u * q_local);
    vector<double> C_full(t * u * r);
    vector<double> D_buff, D_full;
    vector<double> C_local_out(p_local * q * r);

    // Read tensor data using MPI Subarray
    MPI_File fh;
    MPI_Datatype filetype_A, filetype_B, filetype_C;
    MPI_Status status;

    // A[s,t,p] - read p_local slice
    int A_sizes[3] = {s, t, p};
    int A_subsizes[3] = {s, t, p_local};
    int A_starts[3] = {0, 0, rank * p_local};
    MPI_Type_create_subarray(3, A_sizes, A_subsizes, A_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_A);
    MPI_Type_commit(&filetype_A);

    // B[s,u,q] - read q_local slice
    int B_sizes[3] = {s, u, q};
    int B_subsizes[3] = {s, u, q_local};
    int B_starts[3] = {0, 0, rank * q_local};
    MPI_Type_create_subarray(3, B_sizes, B_subsizes, B_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_B);
    MPI_Type_commit(&filetype_B);

    // C(p,q,r) - read ALL data
    int C_sizes[3] = {t, u, r};
    int C_subsizes[3] = {t, u, r};
    int C_starts[3] = {0, 0, 0};
    MPI_Type_create_subarray(3, C_sizes, C_subsizes, C_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_C);
    MPI_Type_commit(&filetype_C);

    // Read A
    string a_file = data_dir + "/A_tc1.bin";
    MPI_File_open(comm, a_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_A, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, A_local.data(), s * t * p_local, MPI_DOUBLE, &status);
    MPI_File_close(&fh);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: A_local read from " << a_file << endl);

    // Read B
    string b_file = data_dir + "/B_tc1.bin";
    MPI_File_open(comm, b_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_B, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, B_local.data(), s * u * q_local, MPI_DOUBLE, &status);
    MPI_File_close(&fh);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: B_local read from " << b_file << endl);

    // Read C full
    int count = 0;
    if (rank == 0) {
        count = t * u * r;
    }
    string c_file = data_dir + "/C_tc1.bin";
    MPI_File_open(comm, c_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_C, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, C_full.data(), count, MPI_DOUBLE, &status);
    MPI_File_close(&fh);
    DEBUG_PRINT(cout << "rank " << rank << " tc1: C_full read from " << c_file << endl);
    MPI_Type_free(&filetype_C);

    MPI_Type_free(&filetype_A);
    MPI_Type_free(&filetype_B);

    /*****************************************************************************/
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    tensor_contract_3way_tc1_opt(A_local, B_local, C_full, D_buff, C_local_out, D_full, comm, s, t, u, p, q, r, p_local,
                                 q_local, rank, size);

    MPI_Barrier(comm);
    double end_time = MPI_Wtime();
    /*****************************************************************************/

    if (rank == 0) {
        // long long total_flops = 2LL * s * t * u * p * q * r;
        // double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time) << " s" << endl;
    }

    // Gather and output
    vector<double> C_out_full;
    if (rank == 0) {
        C_out_full.resize(p * q * r);
    }

    vector<double> recv_buf;
    if (rank == 0) {
        recv_buf.resize(p_local * q * r * size);
    }

    MPI_Gather(C_local_out.data(), p_local * q * r, MPI_DOUBLE, recv_buf.data(), p_local * q * r, MPI_DOUBLE, 0, comm);

    if (rank == 0) {
        string out_file = data_dir + "/result_tc1.bin";
        write_tensor_to_file(out_file, recv_buf);
        cout << "Result written to " << out_file << endl;
    }
}

// ========================
// Test Case 2: (s,p,t) x (t,q,u) x (u,r,s) -> (p,q,r)
// A[s,p,t], B[t,q,u], C[u,r,s] -> output[p,q,r]
// p=s=8000, q=u=4000, r=t=2
// Distribution: A along p, B along q, C replicated
// Algorithm: B*C over u, then E*A over s,t with Alltoallv exchange
// ========================
void testcase2(MPI_Comm comm, const string& data_dir)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int p = 8000, q = 4000, u = 4000, s = 8000, t = 2, r = 2;

    const int p_local = p / size;
    const int q_local = q / size;

    if (rank == 0) {
        cout << "\nTest Case 2: (s,p,t) x (t,q,u) x (u,r,s) -> (p,q,r)"
             << ", shapes: (" << s << "," << p << "," << t << ") x (" << t << "," << q << "," << u << ") x (" << u
             << "," << r << "," << s << ") -> (" << p << "," << q << "," << r << ")\n";
        cout << "Optimization: Reorder layouts for contiguous inner loops\n";
    }

    vector<double> A_local(s * p_local * t);
    vector<double> B_local(t * q_local * u);
    vector<double> C_full(u * r * s);
    vector<double> E_buff, E_full;
    vector<double> C_local_out(p_local * q * r);

    // Read tensor data using MPI Subarray
    MPI_File fh;
    MPI_Datatype filetype_A, filetype_B, filetype_C;
    MPI_Status status;

    // A[s,p,t] - read p_local slice
    int A_sizes[3] = {s, p, t};
    int A_subsizes[3] = {s, p_local, t};
    int A_starts[3] = {0, rank * p_local, 0};
    MPI_Type_create_subarray(3, A_sizes, A_subsizes, A_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_A);
    MPI_Type_commit(&filetype_A);

    // B[t,q,u] - read q_local slice
    int B_sizes[3] = {t, q, u};
    int B_subsizes[3] = {t, q_local, u};
    int B_starts[3] = {0, rank * q_local, 0};
    MPI_Type_create_subarray(3, B_sizes, B_subsizes, B_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_B);
    MPI_Type_commit(&filetype_B);

    // C(p,q,r) - read ALL data
    int C_sizes[3] = {u, r, s};
    int C_subsizes[3] = {u, r, s};
    int C_starts[3] = {0, 0, 0};
    MPI_Type_create_subarray(3, C_sizes, C_subsizes, C_starts, MPI_ORDER_C, MPI_DOUBLE, &filetype_C);
    MPI_Type_commit(&filetype_C);

    // Read A
    string a_file = data_dir + "/A_tc2.bin";
    MPI_File_open(comm, a_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_A, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, A_local.data(), s * p_local * t, MPI_DOUBLE, &status);
    MPI_File_close(&fh);

    // Read B
    string b_file = data_dir + "/B_tc2.bin";
    MPI_File_open(comm, b_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_B, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, B_local.data(), t * q_local * u, MPI_DOUBLE, &status);
    MPI_File_close(&fh);

    // Read C full
    int count = 0;
    if (rank == 0) {
        count = u * s * r;
    }
    string c_file = data_dir + "/C_tc2.bin";
    MPI_File_open(comm, c_file.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype_C, "native", MPI_INFO_NULL);
    MPI_File_read_at(fh, 0, C_full.data(), count, MPI_DOUBLE, &status);
    MPI_File_close(&fh);
    DEBUG_PRINT(cout << "rank " << rank << " tc2: C_full read from " << c_file << endl);

    MPI_Type_free(&filetype_A);
    MPI_Type_free(&filetype_B);
    MPI_Type_free(&filetype_C);

    /*****************************************************************************/
    /********************************* 计时区间开始 *******************************/
    /*****************************************************************************/
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();

    tensor_contract_3way_tc2_opt(A_local, B_local, C_full, E_buff, C_local_out, E_full, comm, s, p, t, q, u, r, p_local,
                                 q_local, rank, size);

    MPI_Barrier(comm);
    double end_time = MPI_Wtime();
    /*****************************************************************************/
    /********************************* 计时区间结束 *******************************/
    /*****************************************************************************/

    if (rank == 0) {
        // long long total_flops = 2LL * s * p * t * q * u * r;
        // double gflops = total_flops / ((end_time - start_time) * 1e9);
        cout << "rank " << rank << " time: " << (end_time - start_time) << " s" << endl;
    }

    // Gather and output
    vector<double> C_out_full;
    if (rank == 0) {
        C_out_full.resize(p * q * r);
    }

    vector<double> recv_buf;
    if (rank == 0) {
        recv_buf.resize(p_local * q * r * size);
    }

    MPI_Gather(C_local_out.data(), p_local * q * r, MPI_DOUBLE, recv_buf.data(), p_local * q * r, MPI_DOUBLE, 0, comm);

    if (rank == 0) {
        for (int rk = 0; rk < size; ++rk) {
            for (int pi = 0; pi < p_local; ++pi) {
                for (int qi = 0; qi < q; ++qi) {
                    for (int ri = 0; ri < r; ++ri) {
                        int src_idx = ((rk * p_local + pi) * q + qi) * r + ri;
                        int dst_p = rk * p_local + pi;
                        C_out_full[(dst_p * q + qi) * r + ri] = recv_buf[src_idx];
                    }
                }
            }
        }
        string out_file = data_dir + "/result_tc2.bin";
        write_tensor_to_file(out_file, C_out_full);
        cout << "Result written to " << out_file << endl;
    }
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    string data_dir = "tensor_data";
    if (argc > 1) {
        data_dir = argv[1];
    }

    testcase1(MPI_COMM_WORLD, data_dir);
    testcase2(MPI_COMM_WORLD, data_dir);

    MPI_Finalize();
    return 0;
}
