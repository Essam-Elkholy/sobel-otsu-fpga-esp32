# Results

|**Metric**|**Result**|
|-|-:|
|**ESP32 processing time — average / observed minimum / observed maximum (BloodMNIST recording)**|**32.42 / 31.4 / 34.3 ms**|
|**Largest observed browser display gap (BloodMNIST recording)**|**1,977 ms**|
|**Browser Display FPS — average / observed minimum / observed maximum (second recording)**|**5.95 / 4.7 / 6.6 FPS**|
|**Pixel mismatches against Python (one 160 × 120 ESP32-CAM frame)**|**0 / 19,200**|
|**Applied Otsu threshold — ESP32 / Python (same frame)**|**77 / 77**|



The processing and gap results came from 54 readings sampled once per second in the 54.03 s BloodMNIST recording. 
Display FPS summarizes 70 once-per-second samples of the browser's rolling FPS in the 69.60 s second recording. 
The pixel comparison used the same grayscale input for both implementations.

