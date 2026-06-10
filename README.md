# <h1 align="center"> Joint despeckling and thermal noise compensation:<br/> Application to Sentinel-1 images of the Arctic </h1>

Inès Meraoumia, Debanshu Ratha, Emanuele Dalsasso, Johannes Lohse, Florence Tupin, Andrea Marinoni, Loïc Denis

## Reference

This repository contains information and code of our paper published in the IEEE transactions on Geoscience and Remote Sensing.

## Abstract

Synthetic Aperture Radar (SAR) images offer crucial information for studying and monitoring sea ice in the Arctic. Sentinel-1 captures images of the area using an extremely wide swath for reduced revisit time. The backscattered signal from sea ice and open water is often very weak, making it difficult to distinguish from the sensor thermal noise floor. Thermal noise impacts the images by generating a bias and increasing the fluctuations related to speckle phenomenon.
Analyzing these images requires both correcting this bias and reducing fluctuations without blurring out the image content. The acquisition of several sub-swaths in a single pass using Terrain Observation with Progressive Scans (TOPS) produces images that exhibit, after compensation for antenna gains, a non-uniform thermal noise floor and strong discontinuities between sub-swaths. Denoising techniques must take these specificities into account to restore the images.
    
This paper introduces a joint approach to remove the thermal noise offset and suppress fluctuations due to speckle and thermal noise. Compensating at once for all these effects largely reduces artifacts at the boundary between sub-swaths. We demonstrate using both numerical simulations and actual Sentinel-1 images that debiased polarimetric  reflectivities can be recovered and fluctuations strongly reduced while preserving fine spatial structures.

![scheme_of_the_method](./images/proposed_approach.jpg)

## Some results:

![restoration_results](./images/results_real_data.png)

> Application to an actual Sentinel-1 EW GRDM image (HV polarization channel) of an area in Northern Russia (\copyright ESA): (a) original image; (b) after correcting for the thermal noise bias; (c-e) restored image by despeckling image (a) and subtracting the thermal _a posteriori_; (f) proposed method: restoration of image (b) with a network aware of the thermal noise map. Artifacts pointed by red arrows are visible at the boundary between the sub-swaths indicated by the vertical dashed line in (a) for methods (c-e) and are almost absent of the result (f).
  

 ---

  
     


![ice_classification_results](./images/ice_classification_results.png)

> Close-up comparison of ice type classification results after different despeckling methods. Red rectangles outline validation ROIs used for quantitative evaluation. The results show that our proposed method significantly reduces speckle effects in the classification result while maintaining spatial details. Furthermore, swath boundary artifacts pointed by the red arrows in the results from MuLoG, SARBM3D, and the baseline deep neural network, are successfully suppressed.

## Code:

We provide the file that defines the network architecture and loss function. We will also release a demo code and the network as soon as possible.
