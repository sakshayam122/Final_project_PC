When Does the GPU Become Faster?
Sakshyam Sapkota | CSC 410 - Parallel Computing

What I built
------------
I wanted to see when it makes sense to send work to a GPU. My C++ program
chooses how to multiply two square matrices or apply a Gaussian blur to an
image. It generates its own test data, so you only need to give it a task
and a size.

The program times a regular CPU loop, OpenMP threads and CUDA kernels.
It saves the fastest settings for each size it tests. When you enter a new
size, it uses the closest saved size for that task. If two sizes are equally
close, it uses the smaller one.

How to run it
-------------
Extract the source ZIP and open the folder containing Makefile. Use a fresh
copy if you want to keep earlier results. Running "all" replaces the results
for the current build.

For Google Colab, select a T4 GPU runtime and change to the source folder.
Run these lines in a code cell. The thread limit matches my benchmark.

    %env OMP_THREAD_LIMIT=2
    !make gpu CUDA_ARCH=sm_75
    !./adaptive all
    !python3 check.py gpu

In a Linux terminal with a T4, replace the first line with
export OMP_THREAD_LIMIT=2 and remove the ! prefixes. You need GNU Make,
g++ with OpenMP, Python 3 and the CUDA toolkit.

For a CPU-only run without CUDA, use these Linux commands.

    make cpu
    ./adaptive all
    python3 check.py cpu

Try it in Colab
---------------
After the benchmark finishes, run these commands in the same session.

    !./adaptive run matrix 12
    !./adaptive run matrix 48
    !./adaptive run matrix 56
    !./adaptive run convolution 56

The last two commands use the same dimensions for different tasks.
"convolution" runs the Gaussian blur. If you see N=56 and nearest=64,
the program borrowed the settings from 64 but still ran a 56 x 56 job.
The output shows which method ran and how long it took in milliseconds.

What I found
------------
On my Colab Tesla T4, CUDA won at every size I tested from 56 x 56 onward
for matrix multiplication and from 96 x 96 onward for Gaussian blur.
For smaller jobs, moving data to the GPU and back could take longer than
the CPU needed to finish the whole job. The results can vary by machine.

Open results/gpu/summary.txt for the GPU run or results/cpu/summary.txt
for the CPU-only run. The checker also creates crossover.csv with timings
by size. If the program reports a hardware or build mismatch, rerun "all"
and the matching checker with the same thread limit you use for the demo.
