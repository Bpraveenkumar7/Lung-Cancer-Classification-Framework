"""Parameter and multiply-accumulate counts for the archived FixedImprovedUNet."""
import json

def count(width=512):
    if width <= 0 or width % 16:
        raise ValueError("Input width must be positive and divisible by 16")
    trainable, nontrainable, macs = 0, 0, 0
    def conv(nin,nout,k,pixels):
        nonlocal trainable,macs
        trainable += k*k*nin*nout + nout
        macs += pixels*k*k*nin*nout
    def block(nin,nout,side):
        nonlocal trainable,nontrainable
        for inputs in [nin,nout]:
            conv(inputs,nout,3,side**2)
            trainable += 2*nout  # BN scale and shift
            nontrainable += 2*nout  # BN moving mean and variance
    channels=[32,64,128,256,512]
    side=width
    nin=1
    for nout in channels:
        block(nin,nout,side)
        nin=nout
        if nout != channels[-1]:
            side//=2
    for nout in reversed(channels[:-1]):
        conv(nin,nout,2,side**2)  # transpose convolution, kernel 2, stride 2
        side*=2
        block(2*nout,nout,side)
        nin=nout
    conv(nin,1,1,width**2)
    return {"trainable_parameters":trainable,"nontrainable_parameters":nontrainable,
            "total_parameters":trainable+nontrainable,"convolution_MACs_per_slice":macs}

if __name__=="__main__":
    print(json.dumps(count(),indent=2))
