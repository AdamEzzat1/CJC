import mpmath as mp,struct,math
mp.mp.dps=60
b=lambda x: struct.pack(">d",x).hex()
xs=[-700.,-300.,-100.,-60.,-40.,-37.,-36.5,-30.,-20.,-14.471875,-10.,-7.25,-5.,-3.,-2.,-1.1923828125,-1.,-.5,-.1,-1e-3,-1e-10,1e-10,1e-3,.1,.5,1.,1.5,2.,3.,5.,10.,20.,36.5,40.,700.]
print("const REFERENCE: [(f64, u64); %d] = ["%len(xs))
for x in xs:
    X=mp.mpf(x); print(f"    ({x!r}, 0x{b(float(X*mp.tanh(mp.log1p(mp.exp(X)))))}),")
print("];")
