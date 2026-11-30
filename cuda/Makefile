libdecoder.so: decoder.cu decoder.h
	nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -o $@ decoder.cu

clean:
	rm -f libdecoder.so
