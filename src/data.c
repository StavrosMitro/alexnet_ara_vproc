//
// File:        data.c
// Description: Provide functions for data process 
// Author:      Haris Wang
//
// #include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <string.h>
#include "data.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "image_inference.h"
#include "cifar10_dataset.h"


static int dataset_cursor = 0;


void make_image(image *img, int w, int h, int c)
{
    /**
     * Make image
     * 
     * Input:
     *      w, h, c
     * Output:
     *      img
     * */
    // printf("entering make_image\n");
    img->w = w;
    img->h = h;
    img->c = c;
    img->data = (float *)malloc(h*w*c * sizeof(float));
    // printf("malloc completed, no segmetation fault in make_image function\n");
}

void free_image(image *img)
{
    if (img->data)
        free(img->data);
}


static float get_pixel(image *img, unsigned int x, unsigned int y, unsigned int c)
{
    assert(x<(img->w) && y<(img->h) && c<(img->c));
    return img->data[c*img->w*img->h+y*img->w+x];
}

static void set_pixel(image *img, float value, unsigned int x, unsigned int y, unsigned int c)
{
    if (x < 0 || y < 0 || c < 0 || x >= (img->w) || y >= (img->h) || c >= (img->c)) return;
    assert(x<(img->w) && y<(img->h) && c<(img->c));
    img->data[c*(img->w)*(img->h)+y*(img->w)+x] = value;
}

static void add_pixel(image *img, float value, unsigned int x, unsigned int y, unsigned int c)
{
    assert(x<(img->w) && y<(img->h) && c<(img->c));
    img->data[c*(img->w)*(img->h)+y*(img->w)+x] += value;
}

void horizontal_flip(image *im)
{
    /**
     * Data argumention : horizontal flip
     * */
    float *tmp = (float *)malloc(im->w * im->h * im->c * sizeof(float));
    for (short z = 0; z < im->c; z++)
    {
        for (short y = 0; y < im->h; y++)
        {
            register int st_idx = y * im->w + z * im->w * im->h;
            for (short x = 0; x < im->w; x++)
                tmp[st_idx+x] = im->data[st_idx+im->w-x];
        }
    }
    memcpy(im->data, tmp, im->w * im->h * im->c * sizeof(float));
    free(tmp);
}

void resize_image(image *im, int w, int h)
{
    //here im->h and im->c express the original dims of the image, 
    //while through passing values w,h are the wanted by the network
    image resized, part;
    make_image(&resized, w, h, im->c);
    make_image(&part,  w, im->h, im->c);
    float   w_scale = (im->w-1) * 1.0 / (w-1),
            h_scale = (im->h-1) * 1.0 / (h-1);
    register float val;
    register unsigned int r, c, k;
    for (k = 0; k < im->c; ++k){
        for (r = 0; r < im->h; ++r){
            for (c = 0; c < w; ++c){
                val = 0;
                if (c == w-1 || im->w == 1) {
                    val = get_pixel(im, im->w-1, r, k);
                }else {
                    float sx = c * w_scale;
                    int   ix = (int)sx;
                    float dx = sx - ix;
                    val = (1 - dx) * get_pixel(im, ix, r, k) + dx * get_pixel(im, ix+1, r, k);
                }
                set_pixel(&part, val, c, r, k);
            }
        }
    }
    for (k = 0; k < im->c; ++k){
        for (r = 0; r < h; ++r){
            float sy = r * h_scale;
            int   iy = (int) sy;
            float dy = sy - iy;
            for (c = 0; c < w; ++c){
                val = (1-dy) * get_pixel(&part, c, iy, k);
                set_pixel(&resized, val, c, r, k);
            }
            if (r == h-1 || im->h == 1) continue;
            for (c = 0; c < w; ++c){
                val = dy * get_pixel(&part, c, iy+1, k);
                add_pixel(&resized, val, c, r, k);
            }
        }
    }

    // memcpy(im, &resized, sizeof(image)); //this cause segmentation fault

    free(im->data);      // free the original allocation before overwriting the pointer
    im->w = resized.w;
    im->h = resized.h;
    im->c = resized.c;
    im->data = resized.data;
    resized.data = NULL;

    free_image(&part);
    free_image(&resized);
}

image load_image(const unsigned char *start_img, int W, int H, int channels, int is_h_flip) //we want to pass a pointer to the start of the array of each image.
{ //so that 4d array w,h,c,image and we traverse through arrays




    /**
     * load image from file
     * 
     * Input:
     *      filename
     *      channels
     *      is_h_filp   whether to apply horizontal flip
     * Return:
     *      image
     * */

    int w=img_data_w;
    int h=img_data_h;
    int c=img_data_c;
    const unsigned char *data = start_img;
    if (!data)
    {
        printf("Error! Can't load image %p! \n", start_img);
        image empty;
        int fallback_c = channels ? channels : img_data_c;
        make_image(&empty, W, H, fallback_c);
        memset(empty.data, 0, W * H * fallback_c * sizeof(float));
        return empty;
    }
    if (channels)
    {
        c=channels;
    } 
    image img;
    make_image(&img, w, h, c);
    register int dst_idx, src_idx;
    for (int k = 0; k < c; k++)
    {
        for (int j = 0; j < h; j++)
        {
            for (int i = 0; i < w; i++)
            {
                dst_idx = i + w*j + w*h*k;
                src_idx = k + c*i + c*w*j;
                img.data[dst_idx] = (float)data[src_idx] / 127.5 - 1;
            }
        }
    }
    // printf("inside load image before resizing the image\n");
    if ((h&&w) && (H!=img.h || W!=img.w)) {
        // printf("this image needs resizing\n");
        resize_image(&img, H, W);
    }
        
    
    if (is_h_flip) {
        // printf("this image needs flipping\n");
        horizontal_flip(&img);
    }

    return img;
}


void get_next_batch(int n, float *X, int *Y, 
                    int w, int h, int c, int CLASSES )
{
    /**
     * sample next batch of data for training model
     * * Input:
     * n
     * w, h, c
     * CLASSES
     * Output:
     * X   [n,c,h,w]
     * Y   [n]
     * */
    (void)CLASSES;
    if (n <= 0) return;

    image img;
    int imagesize_floats = w * h * c; // Size for the output float array
    int image_bytes = w * h * c;      // Size of the raw image in the binary array (1 byte per pixel channel)

    int total = cifar10_count;
    if (total <= 0) return;

    for (int i = 0; i < n; i++)
    {
        int idx = (dataset_cursor + i) % total;
        unsigned int start = idx * image_bytes;

        Y[i] = cifar10_labels[idx];
        
        img = load_image(cifar10_data + start, w, h, c, 0);
        memcpy(X + i * imagesize_floats, img.data, imagesize_floats * sizeof(float));
        
        free_image(&img);
    }
    dataset_cursor = (dataset_cursor + n) % total;
}



void get_same_batch(int n, float *X, int *Y, 
                        int w, int h, int c, int CLASSES )
{
    /**
     * sample next batch of data for training model
     * 
     * Input:
     *      n
     *      w, h, c
     *      CLASSES
     *      fp
     * Output:
     *      X   [n,c,h,w]
     *      Y   [n]
     * */
    (void)CLASSES;
    if (n <= 0) return;

    int total = cifar10_count;
    if (total <= 0) return;

    int imagesize_floats = w * h * c;
    int image_bytes = w * h * c;

    // Pin the batch window once so every call reuses the same samples.
    static int fixed_batch_start = -1;
    if (fixed_batch_start < 0 || fixed_batch_start >= total)
        fixed_batch_start = dataset_cursor % total;

    for (int i = 0; i < n; i++)
    {
        int idx = (fixed_batch_start + i) % total;
        unsigned int start = idx * image_bytes;

        Y[i] = cifar10_labels[idx];

        image img = load_image(cifar10_data + start, w, h, c, 0);
        memcpy(X + i * imagesize_floats, img.data, imagesize_floats * sizeof(float));
        free_image(&img);
    }

}








void get_random_batch(int n, float *X, int *Y, 
                        int w, int h, int c, int CLASSES)
{
    //
    // not recommended
    //
    /**
     * sample random batch of data
     * 
     * Input:
     *      n
     *      w, h, c
     *      CLASSES
     * Output:
     *      X   [n,c,h,w]
     *      Y   [n]
     * */
    image img;
    make_image(&img, w, h, c);
    for (int i = 0; i < n; i++)
    {
        int idx = rand() % cifar10_count;
        unsigned int start = cifar10_offsets[idx];
        img = load_image(cifar10_data + start, w, h, c, 0);
        memcpy(X+i*w*h*c, img.data, w*h*c*sizeof(float));
        Y[i] = cifar10_labels[idx];
    }
    free_image(&img);
}


int get_dataset_count(void)
{
    return cifar10_count;
}
