#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/cudaarithm.hpp>
#include <chrono>
#include <string>

using namespace std;
using namespace cv;

// --- FUNCIÓN CPU (Lenta en HD) ---
void processCPU(const Mat& input, Mat& output) {
    Mat gray, equalized, blurred, morphed;
    
    // Proceso secuencial: Píxel por píxel
    cvtColor(input, gray, COLOR_BGR2GRAY);
    equalizeHist(gray, equalized);
    GaussianBlur(equalized, blurred, Size(5, 5), 1.5);
    
    Mat element = getStructuringElement(MORPH_RECT, Size(3, 3));
    dilate(blurred, morphed, element);
    
    Canny(morphed, output, 50, 150);
}

int main(int argc, char** argv) {
    if (cuda::getCudaEnabledDeviceCount() == 0) {
        cerr << "¡Error! No se detectó dispositivo CUDA compatible." << endl;
        return -1;
    }
    
    cuda::printShortCudaDeviceInfo(cuda::getDevice());

    VideoCapture cap(0); 
    if (!cap.isOpened()) {
        cerr << "Error abriendo webcam." << endl;
        return -1;
    }

    Mat frame;
    Mat cpu_result, gpu_result_downloaded;

    // --- INICIALIZACIÓN DE FILTROS GPU ---
    // Creamos los filtros una sola vez. 
    // NOTA: Como cambiamos el tamaño de imagen, los filtros se adaptan solos, 
    // pero es bueno saber que trabajan sobre CV_8UC1.
    Ptr<cuda::Filter> gaussianFilter = cuda::createGaussianFilter(CV_8UC1, CV_8UC1, Size(5, 5), 1.5);
    Ptr<cuda::Filter> morphologyFilter = cuda::createMorphologyFilter(MORPH_DILATE, CV_8UC1, getStructuringElement(MORPH_RECT, Size(3, 3)));
    Ptr<cuda::CannyEdgeDetector> cannyFilter = cuda::createCannyEdgeDetector(50, 150);
    
    cuda::GpuMat d_frame, d_gray, d_equalized, d_blurred, d_morphed, d_edges;

    // Configurar ventanas para que se ajusten a la pantalla (porque 1080p es muy grande)
    namedWindow("Resultado CPU (Lento)", WINDOW_NORMAL);
    namedWindow("Resultado GPU (Rapido)", WINDOW_NORMAL);
    resizeWindow("Resultado CPU (Lento)", 640, 360);
    resizeWindow("Resultado GPU (Rapido)", 640, 360);

    cout << "\n--- Iniciando Pipeline en FULL HD (1920x1080) ---" << endl;
    cout << "La CPU debería ponerse lenta, la GPU debe volar." << endl;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        // --- EL CAMBIO CLAVE: FORZAR FULL HD ---
        // Aunque tu cámara no sea HD, esto "estira" la imagen a 2 millones de píxeles
        // obligando al procesador a trabajar mucho más.
        resize(frame, frame, Size(1920, 1080));

        // 1. MEDICIÓN CPU
        auto start_cpu = chrono::high_resolution_clock::now();
        processCPU(frame, cpu_result);
        auto end_cpu = chrono::high_resolution_clock::now();
        double time_cpu = chrono::duration<double, milli>(end_cpu - start_cpu).count();

        // 2. MEDICIÓN GPU
        auto start_gpu = chrono::high_resolution_clock::now();
        
        d_frame.upload(frame); // Subir 2 millones de píxeles
        
        cuda::cvtColor(d_frame, d_gray, COLOR_BGR2GRAY);
        cuda::equalizeHist(d_gray, d_equalized);
        
        gaussianFilter->apply(d_equalized, d_blurred);
        morphologyFilter->apply(d_blurred, d_morphed);
        cannyFilter->detect(d_morphed, d_edges);
        
        d_edges.download(gpu_result_downloaded); // Bajar resultado
        
        auto end_gpu = chrono::high_resolution_clock::now();
        double time_gpu = chrono::duration<double, milli>(end_gpu - start_gpu).count();

        // CÁLCULO DE ACELERACIÓN
        double speedup = time_cpu / time_gpu;
        string speed_text = "x" + to_string((int)speedup) + " mas rapido";

        // VISUALIZACIÓN DE DATOS
        // CPU
        putText(cpu_result, "CPU: " + to_string(time_cpu) + " ms", Point(30, 80), FONT_HERSHEY_SIMPLEX, 1.5, Scalar(255), 3);
        putText(cpu_result, "Resolucion: 1920x1080", Point(30, 150), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(255), 2);

        // GPU
        putText(gpu_result_downloaded, "GPU: " + to_string(time_gpu) + " ms", Point(30, 80), FONT_HERSHEY_SIMPLEX, 1.5, Scalar(255), 3);
        
        // Mostrar cuantas veces es más rápido en verde o amarillo
        Scalar color = (speedup > 5.0) ? Scalar(255) : Scalar(100); // Blanco brillante si es muy rápido
        putText(gpu_result_downloaded, speed_text, Point(30, 150), FONT_HERSHEY_SIMPLEX, 1.2, color, 3);

        imshow("Resultado CPU (Lento)", cpu_result);
        imshow("Resultado GPU (Rapido)", gpu_result_downloaded);

        if (waitKey(1) == 'q') break;
    }

    return 0;
}