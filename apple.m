#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <limits.h>

/* BF16 is loaded as two bytes so its on-wire byte order is explicit. */
static NSString *const kernelSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void project(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], constant ulong &rows [[buffer(3)]], constant ulong &inDim [[buffer(4)]], constant ulong &outDim [[buffer(5)]], uint2 p [[thread_position_in_grid]]) {\n"
"  ulong o=p.x, r=p.y; if (o>=outDim || r>=rows) return;\n"
"  float sum=0; for (ulong i=0;i<inDim;i++) { ulong j=2*(o*inDim+i); uint bits=(uint(w[j]) | (uint(w[j+1])<<8))<<16; sum=fma(as_type<float>(bits), x[r*inDim+i], sum); }\n"
"  y[r*outDim+o]=sum;\n"
"}\n";

#import <CoreML/CoreML.h>

static void vi(NSMutableData *d, uint64_t n) {
    while (n >= 128) { uint8_t b = (uint8_t)n | 128; [d appendBytes:&b length:1]; n >>= 7; }
    uint8_t b = (uint8_t)n; [d appendBytes:&b length:1];
}
static void pv(NSMutableData *d, unsigned tag, uint64_t n) { vi(d, (uint64_t)tag << 3); vi(d,n); }
static void pb(NSMutableData *d, unsigned tag, NSData *b) { vi(d, ((uint64_t)tag << 3) | 2); vi(d,b.length); [d appendData:b]; }
static void ps(NSMutableData *d, unsigned tag, NSString *s) { pb(d,tag,[s dataUsingEncoding:NSUTF8StringEncoding]); }
static NSMutableData *msg(void) { return [NSMutableData data]; }
static NSData *feature(NSString *name, unsigned long channels, unsigned long rows) {
    NSMutableData *a=msg(), *type=msg(), *f=msg();
    pv(a,1,channels); pv(a,1,1); pv(a,1,rows); pv(a,2,65568);
    pb(type,5,a); ps(f,1,name); pb(f,3,type); return f;
}
static int ane(const unsigned char *bf16, const float *x, float *y,
               unsigned long rows, unsigned long in_dim, unsigned long out_dim) {
    NSError *error=nil;
    NSMutableData *desc=msg(), *model=msg(), *net=msg(), *layer=msg(), *conv=msg(), *weights=msg();
    pb(desc,1,feature(@"x",in_dim,rows)); pb(desc,10,feature(@"y",out_dim,rows));
    pv(model,1,4); pb(model,2,desc);
    pv(conv,1,out_dim); pv(conv,2,in_dim); pv(conv,20,1); pv(conv,20,1); pb(conv,50,msg());
    size_t count=(size_t)in_dim*out_dim;
    NSMutableData *floats=[NSMutableData dataWithLength:count*sizeof(float)];
    if (!floats) return 3;
    uint32_t *bits=floats.mutableBytes;
    for(size_t i=0;i<count;i++) bits[i]=((uint32_t)bf16[2*i] | (uint32_t)bf16[2*i+1]<<8)<<16;
    pb(weights,1,floats); pb(conv,90,weights);
    ps(layer,1,@"projection"); ps(layer,2,@"x"); ps(layer,3,@"y"); pb(layer,100,conv);
    pb(net,1,layer); pb(model,500,net);
    NSString *root=NSTemporaryDirectory();
    NSString *name=[NSString stringWithFormat:@"bw-%@.mlmodel",NSUUID.UUID.UUIDString];
    NSURL *source=[NSURL fileURLWithPath:[root stringByAppendingPathComponent:name]];
    NSURL *compiled=nil;
    int rc=4;
    { if (![model writeToURL:source options:NSDataWritingAtomic error:&error]) goto done;
    compiled=[MLModel compileModelAtURL:source error:&error];
    if (!compiled) goto done;
    MLModelConfiguration *config=[MLModelConfiguration new];
    config.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
    MLModel *ml=[MLModel modelWithContentsOfURL:compiled configuration:config error:&error];
    if (!ml) goto done;
    MLMultiArray *input=[[MLMultiArray alloc] initWithShape:@[@(in_dim),@1,@(rows)] dataType:MLMultiArrayDataTypeFloat32 error:&error];
    if (!input) goto done;
    float *in=input.dataPointer;
    for(unsigned long r=0;r<rows;r++) for(unsigned long i=0;i<in_dim;i++) in[i*rows+r]=x[r*in_dim+i];
    MLDictionaryFeatureProvider *provider=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":input} error:&error];
    if (!provider) goto done;
    id<MLFeatureProvider> prediction=[ml predictionFromFeatures:provider error:&error];
    if (!prediction) goto done;
    MLMultiArray *output=[prediction featureValueForName:@"y"].multiArrayValue;
    if (!output || (NSUInteger)output.count != rows*out_dim || output.shape.count != 3) goto done;
    for(unsigned long r=0;r<rows;r++) for(unsigned long o=0;o<out_dim;o++) {
        NSUInteger index=o*output.strides[0].unsignedIntegerValue+r*output.strides[2].unsignedIntegerValue;
        if (output.dataType==MLMultiArrayDataTypeFloat32) y[r*out_dim+o]=((float *)output.dataPointer)[index];
        else if (output.dataType==MLMultiArrayDataTypeDouble) y[r*out_dim+o]=(float)((double *)output.dataPointer)[index];
        else goto done;
    }
    rc=0;
    }
done:
    if (rc) NSLog(@"bw_apple: Core ML failure: %@",error);
    [[NSFileManager defaultManager] removeItemAtURL:source error:nil];
    if (compiled) [[NSFileManager defaultManager] removeItemAtURL:compiled error:nil];
    return rc;
}

static BOOL multiply_size(unsigned long a, unsigned long b, size_t element, size_t *result) {
    if (a && b > SIZE_MAX / a) return NO;
    size_t count = (size_t)a * b;
    if (count > SIZE_MAX / element) return NO;
    *result = count * element;
    return YES;
}

int bw_apple(int device, const unsigned char *bf16, const float *x, float *y,
             unsigned long rows, unsigned long in_dim, unsigned long out_dim) {
    @autoreleasepool {
        size_t ws, xs, ys;
        if (!bf16 || !x || !y || !rows || !in_dim || !out_dim ||
            !multiply_size(out_dim, in_dim, 2, &ws) ||
            !multiply_size(rows, in_dim, sizeof(float), &xs) ||
            !multiply_size(rows, out_dim, sizeof(float), &ys)) return 1;
        if (device == 3) { size_t float_weights; if (!multiply_size(out_dim, in_dim, sizeof(float), &float_weights)) return 1; return ane(bf16, x, y, rows, in_dim, out_dim); }
        if (device != 2) return 2;
        if (rows > UINT_MAX || out_dim > UINT_MAX) return 1;
        static id<MTLDevice> gpu;
        static id<MTLCommandQueue> queue;
        static id<MTLComputePipelineState> pipeline;
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            gpu = MTLCreateSystemDefaultDevice();
            queue = [gpu newCommandQueue];
            NSError *error = nil;
            id<MTLLibrary> lib = [gpu newLibraryWithSource:kernelSource options:nil error:&error];
            id<MTLFunction> fn = [lib newFunctionWithName:@"project"];
            pipeline = fn ? [gpu newComputePipelineStateWithFunction:fn error:&error] : nil;
            if (!pipeline) NSLog(@"bw_apple: Metal initialization failed: %@", error);
        });
        if (!pipeline || !queue || ws > gpu.maxBufferLength || xs > gpu.maxBufferLength || ys > gpu.maxBufferLength) return 3;
        id<MTLBuffer> wb = [gpu newBufferWithBytes:bf16 length:ws options:MTLResourceStorageModeShared];
        id<MTLBuffer> xb = [gpu newBufferWithBytes:x length:xs options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [gpu newBufferWithLength:ys options:MTLResourceStorageModeShared];
        if (!wb || !xb || !yb) return 3;
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!command || !encoder) return 3;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:wb offset:0 atIndex:0]; [encoder setBuffer:xb offset:0 atIndex:1]; [encoder setBuffer:yb offset:0 atIndex:2];
        [encoder setBytes:&rows length:sizeof(rows) atIndex:3]; [encoder setBytes:&in_dim length:sizeof(in_dim) atIndex:4]; [encoder setBytes:&out_dim length:sizeof(out_dim) atIndex:5];
        NSUInteger width = MIN((NSUInteger)32, pipeline.maxTotalThreadsPerThreadgroup);
        [encoder dispatchThreads:MTLSizeMake(out_dim, rows, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) { NSLog(@"bw_apple: Metal execution failed: %@", command.error); return 4; }
        memcpy(y, yb.contents, ys);
        return 0;
    }
}
