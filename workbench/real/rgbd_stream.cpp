// Persistent calibrated global RGB-D. No robot or CAN interfaces.
#include <librealsense2/rs.hpp>
#include <opencv2/core.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

double monotonic_now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main() try {
  rs2::config config;
  config.enable_device("141722071930");
  config.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 15);
  config.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 15);
  rs2::pipeline pipe;
  auto profile = pipe.start(config);
  auto k = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>().get_intrinsics();
  rs2::align align(RS2_STREAM_COLOR);
  std::mutex lock;
  std::condition_variable changed;
  std::atomic<bool> closed{false};
  cv::Mat color, depth;
  double stamp=0., scale=0., sensor_ms=0.;
  unsigned long count=0;
  std::string failure;
  std::thread reader([&] {
    try {
      while (!closed) {
        auto fs=align.process(pipe.wait_for_frames(2000)).as<rs2::frameset>();
        auto c=fs.get_color_frame();
        auto d=fs.get_depth_frame();
        auto t=monotonic_now();
        cv::Mat rgb(480,640,CV_8UC3,(void*)c.get_data(),c.get_stride_in_bytes());
        cv::Mat z(480,640,CV_16UC1,(void*)d.get_data(),d.get_stride_in_bytes());
        std::lock_guard<std::mutex> guard(lock);
        color=rgb.clone(); depth=z.clone(); stamp=t; scale=d.get_units(); sensor_ms=c.get_timestamp(); ++count;
        changed.notify_all();
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> guard(lock); failure=e.what(); changed.notify_all();
    }
  });
  try {
    std::cout << "READY\n" << std::flush;
    std::string command;
    while (std::getline(std::cin,command) && command!="quit") {
      if (command!="frame") throw std::runtime_error("unknown capture request");
      cv::Mat rgb, z;
      double t, units, sensor;
      unsigned long n;
      {
        std::unique_lock<std::mutex> guard(lock);
        changed.wait_for(guard,std::chrono::seconds(3),[&]{return count>0 || !failure.empty();});
        if (!failure.empty()) throw std::runtime_error(failure);
        if (!count || monotonic_now()-stamp>.16) throw std::runtime_error("RGB-D frame is stale");
        rgb=color; z=depth; t=stamp; units=scale; sensor=sensor_ms; n=count;
      }
      std::cout << std::setprecision(15)
        << "{\"stamp\":" << t << ",\"depth_scale\":" << units << ",\"frame\":" << n
        << ",\"sensor_timestamp_ms\":" << sensor
        << ",\"width\":640,\"height\":480,\"fx\":" << k.fx << ",\"fy\":" << k.fy
        << ",\"cx\":" << k.ppx << ",\"cy\":" << k.ppy << ",\"distortion\":[";
      for(int i=0;i<5;++i) std::cout << (i?",":"") << k.coeffs[i];
      std::cout << "]}\n";
      std::cout.write((const char*)rgb.data,640*480*3);
      std::cout.write((const char*)z.data,640*480*2);
      std::cout.flush();
    }
  } catch (...) { closed=true; reader.join(); pipe.stop(); throw; }
  closed=true; reader.join(); pipe.stop();
  return 0;
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
