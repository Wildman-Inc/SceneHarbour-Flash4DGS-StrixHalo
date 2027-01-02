#pragma once
#include "../stage19_cps_io.hpp"
// Stage30 adds one specifically pinned legacy official Coffee checkpoint.
// Keep the original Stage19 public loader's Sear-only default unchanged.
inline std::string verify_stage21_identity(const cps19::Model& m,const std::string& camera,const std::string& g,const std::string& c,const std::string& o){
 using cps19::req;
 if(m.npz_sha=="99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077"){
  req(m.n==450886&&camera=="8e4c31672af8e3e884f3d45ee1c0b057083eb3ff6324c3d79e1a3826b275b052"&&g=="b60bba0ab4d7c1727df8610fd9bafe1798714559fb9323b3855d91eddf774643"&&c=="03b9e997b08d5d5971e9a4bcc29ec3a73a156f53265f941e849e154cf2f752bf"&&o=="68fcebb432a58362c833dc7a685ce0a5697ecbb818fbbe9a9c5548aa514f3501","Sear exact identity");
  return "1e46dea84611e169ea4a1eabc02c1bb3d4188e628eb624366ea8fffedc03fd27";
 }
 req(m.npz_sha=="6db0935bb1efd0f5a773b2ee3c3bc799d36af4974b2d83a4421d9ce133d13c85"&&m.n==665116&&camera=="18696e320193f8e5c504edaec64f4f19471e2ec9ee9d00a3ae6ef4f7b2c698a7"&&g=="af9fa97ee68332928176d8f600e6245ad9ae604916825d00342bf5dcf52592ef"&&c=="3298a3c30f6b9a1ecbf8b3072f9b9b62e611090fdf7fa2f0ebe084998746f8b7"&&o=="862fbeee3e531089b1f8c3f1909591242ebaaac3e2e64f52114da852547fe343","Coffee exact identity");
 return "504092e0d6ad123026a2a8056091dc8be634297dd1fc9a44d2c58d4ec596ed8b";
}
