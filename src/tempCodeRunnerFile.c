    net->bn5.d_input = (float *)calloc(net->bn5.units, sizeof(float));
    net->bn5.d_output = net->relu5.d_input;
    batch_norm_op_backward(&(net->bn5));