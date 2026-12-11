/* SPDX-License-Identifier: Apache-2.0
 *
 * Headless Vulkan 2D textured rendering test & benchmark: uploads a 2D RGBA8 VkImage, binds a
 * VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER descriptor set, draws L textured quads (opaque or
 * alpha-blended, nearest or linear, repeat/clamp/mirror), and optionally writes a PPM for
 * pixel-exact verification against lavapipe and hardware Vulkan GPUs.
 *
 *   vk_tex_test [--size WxH] [--tex WxH] [--layers L] [--frames N] [--filter nearest|linear]
 *               [--wrap repeat|clamp|mirror] [--blend] [--out FILE.ppm]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "tex_frag.h"
#include "tex_vert.h"

#define CHECK(x)                                                                     \
   do {                                                                              \
      VkResult r_ = (x);                                                             \
      if (r_ != VK_SUCCESS) {                                                        \
         fprintf(stderr, "%s:%d: %s failed (%d)\n", __FILE__, __LINE__, #x, (int)r_); \
         exit(1);                                                                    \
      }                                                                              \
   } while (0)

static double now_ms(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static VkPhysicalDevice g_pd;
static VkDevice g_dev;

static uint32_t find_memory(uint32_t bits, VkMemoryPropertyFlags want) {
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(g_pd, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
         return i;
   fprintf(stderr, "no memory type\n");
   exit(1);
}

static void make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer *buf, VkDeviceMemory *mem, void **map) {
   VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
   CHECK(vkCreateBuffer(g_dev, &bi, NULL, buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(g_dev, *buf, &mr);
   VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
                              .memoryTypeIndex = find_memory(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
   CHECK(vkAllocateMemory(g_dev, &ai, NULL, mem));
   CHECK(vkBindBufferMemory(g_dev, *buf, *mem, 0));
   CHECK(vkMapMemory(g_dev, *mem, 0, size, 0, map));
}

static void make_image(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                       VkImage *img, VkDeviceMemory *mem, VkImageView *view) {
   VkImageCreateInfo ii = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt, .extent = {w, h, 1},
                           .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                           .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
   CHECK(vkCreateImage(g_dev, &ii, NULL, img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(g_dev, *img, &mr);
   VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
                              .memoryTypeIndex = find_memory(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
   CHECK(vkAllocateMemory(g_dev, &ai, NULL, mem));
   CHECK(vkBindImageMemory(g_dev, *img, *mem, 0));
   VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                               .subresourceRange = {aspect, 0, 1, 0, 1}};
   CHECK(vkCreateImageView(g_dev, &vi, NULL, view));
}

static VkShaderModule make_shader(const uint32_t *code, size_t bytes) {
   VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code};
   VkShaderModule m;
   CHECK(vkCreateShaderModule(g_dev, &si, NULL, &m));
   return m;
}

int main(int argc, char **argv) {
   uint32_t w = 1920, h = 1080, tw = 1024, th = 1024;
   int layers = 1, frames = 5, blend = 0;
   VkFilter filt = VK_FILTER_LINEAR;
   VkSamplerAddressMode addr = VK_SAMPLER_ADDRESS_MODE_REPEAT;
   const char *out = NULL;
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--size") && i + 1 < argc) sscanf(argv[++i], "%ux%u", &w, &h);
      else if (!strcmp(argv[i], "--tex") && i + 1 < argc) sscanf(argv[++i], "%ux%u", &tw, &th);
      else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--blend")) blend = 1;
      else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
      else if (!strcmp(argv[i], "--filter") && i + 1 < argc) {
         i++;
         filt = !strcmp(argv[i], "nearest") ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
      } else if (!strcmp(argv[i], "--wrap") && i + 1 < argc) {
         i++;
         if (!strcmp(argv[i], "clamp")) addr = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
         else if (!strcmp(argv[i], "mirror")) addr = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
         else addr = VK_SAMPLER_ADDRESS_MODE_REPEAT;
      }
   }

   VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "vk_tex_test", .apiVersion = VK_API_VERSION_1_1};
   VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t n = 1;
   CHECK(vkEnumeratePhysicalDevices(inst, &n, &g_pd) == VK_INCOMPLETE ? VK_SUCCESS : VK_SUCCESS);
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(g_pd, &props);
   fprintf(stderr, "device: %s (Vulkan %u.%u.%u)\n", props.deviceName, VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));

   uint32_t qcount = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &qcount, NULL);
   VkQueueFamilyProperties *qprops = calloc(qcount, sizeof *qprops);
   vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &qcount, qprops);
   uint32_t qfam = 0;
   for (uint32_t i = 0; i < qcount; i++)
      if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qfam = i; break; }
   free(qprops);

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qfam, .queueCount = 1, .pQueuePriorities = &prio};
   VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci};
   CHECK(vkCreateDevice(g_pd, &dci, NULL, &g_dev));
   VkQueue queue;
   vkGetDeviceQueue(g_dev, qfam, 0, &queue);

   VkImage color_img, depth_img, tex_img;
   VkDeviceMemory color_mem, depth_mem, tex_mem;
   VkImageView color_view, depth_view, tex_view;
   make_image(w, h, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
              VK_IMAGE_ASPECT_COLOR_BIT, &color_img, &color_mem, &color_view);
   make_image(w, h, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
              VK_IMAGE_ASPECT_DEPTH_BIT, &depth_img, &depth_mem, &depth_view);
   make_image(tw, th, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
              VK_IMAGE_ASPECT_COLOR_BIT, &tex_img, &tex_mem, &tex_view);

   /* Populate 2D texture staging buffer with smooth gradients + high-frequency detail */
   VkBuffer tex_stage, readback, vbuf;
   VkDeviceMemory tex_smem, rmem, vmem;
   void *tex_map, *rmap, *vmap;
   make_buffer((VkDeviceSize)tw * th * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &tex_stage, &tex_smem, &tex_map);
   uint32_t *tp = (uint32_t *)tex_map;
   for (uint32_t y = 0; y < th; y++) {
      for (uint32_t x = 0; x < tw; x++) {
         uint32_t hv = (x * 73856093u) ^ (y * 19349663u);
         uint32_t r = ((x * 255u) / (tw > 1 ? tw - 1 : 1) + (hv & 31u)) & 255u;
         uint32_t g = ((y * 255u) / (th > 1 ? th - 1 : 1) + ((hv >> 8) & 31u)) & 255u;
         uint32_t b = (((x ^ y) * 19u) + ((hv >> 16) & 63u)) & 255u;
         uint32_t a = blend ? 128u : 255u;
         tp[(size_t)y * tw + x] = r | (g << 8) | (b << 16) | (a << 24);
      }
   }
   make_buffer((VkDeviceSize)w * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &readback, &rmem, &rmap);

   /* L fullscreen quads: (x, y, z, u, v) * 6 vertices per layer */
   typedef struct { float x, y, z, u, v; } Vtx;
   make_buffer((VkDeviceSize)layers * 6 * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vbuf, &vmem, &vmap);
   Vtx *vp = (Vtx *)vmap;
   for (int l = 0; l < layers; l++) {
      float z = 0.9f - 0.02f * (float)l;
      float u0 = -0.25f + 0.05f * (float)l, v0 = -0.15f + 0.03f * (float)l;
      float u1 = u0 + 1.5f, v1 = v0 + 1.5f;
      Vtx q[6] = {
         {-1, -1, z, u0, v0}, { 1, -1, z, u1, v0}, { 1,  1, z, u1, v1},
         {-1, -1, z, u0, v0}, { 1,  1, z, u1, v1}, {-1,  1, z, u0, v1},
      };
      memcpy(vp + l * 6, q, sizeof q);
   }

   VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfam};
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(g_dev, &pci, NULL, &pool));
   VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(g_dev, &cbai, &cmd));

   /* Upload texture once via vkCmdCopyBufferToImage */
   VkCommandBufferBeginInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   CHECK(vkBeginCommandBuffer(cmd, &cbi));
   VkImageMemoryBarrier b1 = {
      VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = tex_img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT};
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
   VkBufferImageCopy bic = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {tw, th, 1}};
   vkCmdCopyBufferToImage(cmd, tex_stage, tex_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
   VkImageMemoryBarrier b2 = {
      VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = tex_img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b2);
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si0 = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
   CHECK(vkQueueSubmit(queue, 1, &si0, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   VkSamplerCreateInfo sci = {
      VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = filt, .minFilter = filt, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = addr, .addressModeV = addr, .addressModeW = addr};
   VkSampler sampler;
   CHECK(vkCreateSampler(g_dev, &sci, NULL, &sampler));

   VkDescriptorSetLayoutBinding dslb = {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT};
   VkDescriptorSetLayoutCreateInfo dslci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &dslb};
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(g_dev, &dslci, NULL, &dsl));
   VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
   VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps};
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(g_dev, &dpci, NULL, &dpool));
   VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl};
   VkDescriptorSet dset;
   CHECK(vkAllocateDescriptorSets(g_dev, &dsai, &dset));
   VkDescriptorImageInfo dii = {.sampler = sampler, .imageView = tex_view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
   VkWriteDescriptorSet wds = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
                               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dii};
   vkUpdateDescriptorSets(g_dev, 1, &wds, 0, NULL);

   VkAttachmentDescription atts[2] = {
      {.format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
       .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
      {.format = VK_FORMAT_D32_SFLOAT, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
       .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
   };
   VkAttachmentReference cref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
   VkAttachmentReference dref = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
   VkSubpassDescription sub = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &cref, .pDepthStencilAttachment = &dref};
   VkRenderPassCreateInfo rpi = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 2, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &sub};
   VkRenderPass rp;
   CHECK(vkCreateRenderPass(g_dev, &rpi, NULL, &rp));

   VkImageView fb_views[2] = {color_view, depth_view};
   VkFramebufferCreateInfo fbi = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp, .attachmentCount = 2, .pAttachments = fb_views, .width = w, .height = h, .layers = 1};
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(g_dev, &fbi, NULL, &fb));

   VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl};
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(g_dev, &plci, NULL, &pl));

   VkShaderModule vs = make_shader(tex_vert, sizeof tex_vert);
   VkShaderModule fs = make_shader(tex_frag, sizeof tex_frag);
   VkPipelineShaderStageCreateInfo stages[2] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
   };
   VkVertexInputBindingDescription vbd = {0, sizeof(Vtx), VK_VERTEX_INPUT_RATE_VERTEX};
   VkVertexInputAttributeDescription vad[2] = {
      {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
      {1, 0, VK_FORMAT_R32G32_SFLOAT, 12},
   };
   VkPipelineVertexInputStateCreateInfo vis = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                                              .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbd,
                                              .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = vad};
   VkPipelineInputAssemblyStateCreateInfo ias = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkViewport vp_v = {0, 0, (float)w, (float)h, 0, 1};
   VkRect2D sc = {{0, 0}, {w, h}};
   VkPipelineViewportStateCreateInfo vps = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp_v, .scissorCount = 1, .pScissors = &sc};
   VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
   VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
   VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                                               .depthTestEnable = VK_TRUE, .depthWriteEnable = blend ? VK_FALSE : VK_TRUE,
                                               .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL};
   VkPipelineColorBlendAttachmentState cba = {
      .blendEnable = blend ? VK_TRUE : VK_FALSE,
      .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA, .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, .colorBlendOp = VK_BLEND_OP_ADD,
      .srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA, .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, .alphaBlendOp = VK_BLEND_OP_ADD,
      .colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba};
   VkGraphicsPipelineCreateInfo gpi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = stages,
                                       .pVertexInputState = &vis, .pInputAssemblyState = &ias, .pViewportState = &vps,
                                       .pRasterizationState = &rs, .pMultisampleState = &ms, .pDepthStencilState = &ds,
                                       .pColorBlendState = &cbs, .layout = pl, .renderPass = rp};
   VkPipeline pipe;
   CHECK(vkCreateGraphicsPipelines(g_dev, VK_NULL_HANDLE, 1, &gpi, NULL, &pipe));

   VkClearValue clears[2] = {{{.float32 = {0.0f, 0.0f, 0.0f, 1.0f}}}, {.depthStencil = {1.0f, 0}}};
   VkDeviceSize voff = 0;
   double t0 = 0.0;
   for (int f = 0; f <= frames; f++) {
      if (f == 1) t0 = now_ms();   /* exclude warmup frame 0 */
      CHECK(vkResetCommandBuffer(cmd, 0));
      CHECK(vkBeginCommandBuffer(cmd, &cbi));
      VkRenderPassBeginInfo rpbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp, .framebuffer = fb,
                                    .renderArea = {{0, 0}, {w, h}}, .clearValueCount = 2, .pClearValues = clears};
      vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, NULL);
      vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf, &voff);
      vkCmdDraw(cmd, (uint32_t)(layers * 6), 1, 0, 0);
      vkCmdEndRenderPass(cmd);
      VkBufferImageCopy rbic = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {w, h, 1}};
      vkCmdCopyImageToBuffer(cmd, color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &rbic);
      CHECK(vkEndCommandBuffer(cmd));
      VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
   }
   double dt = (now_ms() - t0) / (double)frames;
   printf("%ux%u tex=%ux%u layers=%d blend=%d: %.2f ms/frame, %.1f FPS\n", w, h, tw, th, layers, blend, dt, 1000.0 / dt);

   if (out) {
      FILE *fp = fopen(out, "wb");
      fprintf(fp, "P6\n%u %u\n255\n", w, h);
      const uint8_t *p = (const uint8_t *)rmap;
      for (size_t i = 0; i < (size_t)w * h; i++) fwrite(p + 4 * i, 1, 3, fp);
      fclose(fp);
   }
   vkDeviceWaitIdle(g_dev);
   return 0;
}
