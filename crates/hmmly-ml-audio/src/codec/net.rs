//! The network of `EnCodec`, written once over the operations a device offers:
//! [`Ops`] is implemented by the CPU reference here and by the GPU crates.

/// What a device does with a signal and the weights of one layer.
pub trait Ops {
    /// A signal of several channels on the device.
    type Signal;
    /// A convolution with its normalisation.
    type Conv;
    /// A transposed convolution with its normalisation and trim.
    type Upsample;
    /// One LSTM layer.
    type Lstm;
    /// Why an operation failed.
    type Error;

    /// Convolves `x`.
    ///
    /// # Errors
    /// The device's error.
    fn conv(&self, layer: &Self::Conv, x: &Self::Signal) -> Result<Self::Signal, Self::Error>;

    /// Lengthens `x`.
    ///
    /// # Errors
    /// The device's error.
    fn upsample(
        &self,
        layer: &Self::Upsample,
        x: &Self::Signal,
    ) -> Result<Self::Signal, Self::Error>;

    /// Runs `x` through an LSTM layer from a zero state.
    ///
    /// # Errors
    /// The device's error.
    fn lstm(&self, layer: &Self::Lstm, x: &Self::Signal) -> Result<Self::Signal, Self::Error>;

    /// ELU with alpha 1.
    ///
    /// # Errors
    /// The device's error.
    fn elu(&self, x: Self::Signal) -> Result<Self::Signal, Self::Error>;

    /// Adds `other`, of the same shape, to `x`.
    ///
    /// # Errors
    /// The device's error.
    fn add(&self, x: Self::Signal, other: &Self::Signal) -> Result<Self::Signal, Self::Error>;
}

/// A residual unit: two convolutions beside a shortcut.
#[derive(Debug)]
pub struct Residual<C> {
    /// To half the width.
    pub narrow: C,
    /// And back.
    pub widen: C,
    /// Beside them.
    pub shortcut: C,
}

impl<C> Residual<C> {
    fn apply<O: Ops<Conv = C>>(&self, ops: &O, x: O::Signal) -> Result<O::Signal, O::Error> {
        let shortcut = ops.conv(&self.shortcut, &x)?;
        let narrow = ops.conv(&self.narrow, &ops.elu(x)?)?;
        ops.add(ops.conv(&self.widen, &ops.elu(narrow)?)?, &shortcut)
    }

    fn try_map<D, E>(&self, conv: &mut impl FnMut(&C) -> Result<D, E>) -> Result<Residual<D>, E> {
        Ok(Residual {
            narrow: conv(&self.narrow)?,
            widen: conv(&self.widen)?,
            shortcut: conv(&self.shortcut)?,
        })
    }
}

/// The LSTM layers with the input added to their output.
fn recurrent<O: Ops>(ops: &O, layers: &[O::Lstm; 2], x: &O::Signal) -> Result<O::Signal, O::Error> {
    let first = ops.lstm(&layers[0], x)?;
    ops.add(ops.lstm(&layers[1], &first)?, x)
}

/// One downsampling stage.
#[derive(Debug)]
pub struct Down<C> {
    /// Before the downsampling.
    pub residual: Residual<C>,
    /// The strided convolution.
    pub conv: C,
}

/// The encoder's layers.
#[derive(Debug)]
pub struct EncoderNet<C, L> {
    /// Stereo to the first width.
    pub input: C,
    /// Shorter and wider, four times.
    pub stages: Vec<Down<C>>,
    /// Over the shortest signal.
    pub lstm: [L; 2],
    /// To the embedding.
    pub output: C,
}

impl<C, L> EncoderNet<C, L> {
    /// Stereo audio `[2, samples]` to the embedding `[128, frames]`.
    ///
    /// # Errors
    /// The device's error.
    pub fn forward<O: Ops<Conv = C, Lstm = L>>(
        &self,
        ops: &O,
        audio: &O::Signal,
    ) -> Result<O::Signal, O::Error> {
        let mut x = ops.conv(&self.input, audio)?;
        for stage in &self.stages {
            x = ops.conv(&stage.conv, &ops.elu(stage.residual.apply(ops, x)?)?)?;
        }
        let x = recurrent(ops, &self.lstm, &x)?;
        ops.conv(&self.output, &ops.elu(x)?)
    }

    /// The same network with every layer converted, to put it on a device.
    ///
    /// # Errors
    /// The first failed conversion.
    pub fn try_map<D, M, E>(
        &self,
        mut conv: impl FnMut(&C) -> Result<D, E>,
        mut lstm: impl FnMut(&L) -> Result<M, E>,
    ) -> Result<EncoderNet<D, M>, E> {
        Ok(EncoderNet {
            input: conv(&self.input)?,
            stages: self
                .stages
                .iter()
                .map(|stage| {
                    Ok(Down {
                        residual: stage.residual.try_map(&mut conv)?,
                        conv: conv(&stage.conv)?,
                    })
                })
                .collect::<Result<_, E>>()?,
            lstm: [lstm(&self.lstm[0])?, lstm(&self.lstm[1])?],
            output: conv(&self.output)?,
        })
    }
}

/// One upsampling stage.
#[derive(Debug)]
pub struct Up<C, U> {
    /// The transposed convolution.
    pub up: U,
    /// After it.
    pub residual: Residual<C>,
}

/// The decoder's layers.
#[derive(Debug)]
pub struct DecoderNet<C, U, L> {
    /// The embedding to the widest signal.
    pub input: C,
    /// Over the shortest signal.
    pub lstm: [L; 2],
    /// Longer and narrower, four times.
    pub stages: Vec<Up<C, U>>,
    /// To stereo.
    pub output: C,
}

impl<C, U, L> DecoderNet<C, U, L> {
    /// The embedding `[128, frames]` to stereo audio `[2, samples]`.
    ///
    /// # Errors
    /// The device's error.
    pub fn forward<O: Ops<Conv = C, Upsample = U, Lstm = L>>(
        &self,
        ops: &O,
        embedding: &O::Signal,
    ) -> Result<O::Signal, O::Error> {
        let x = ops.conv(&self.input, embedding)?;
        let mut x = recurrent(ops, &self.lstm, &x)?;
        for stage in &self.stages {
            x = ops.upsample(&stage.up, &ops.elu(x)?)?;
            x = stage.residual.apply(ops, x)?;
        }
        ops.conv(&self.output, &ops.elu(x)?)
    }

    /// The same network with every layer converted, to put it on a device.
    ///
    /// # Errors
    /// The first failed conversion.
    pub fn try_map<D, V, M, E>(
        &self,
        mut conv: impl FnMut(&C) -> Result<D, E>,
        mut upsample: impl FnMut(&U) -> Result<V, E>,
        mut lstm: impl FnMut(&L) -> Result<M, E>,
    ) -> Result<DecoderNet<D, V, M>, E> {
        Ok(DecoderNet {
            input: conv(&self.input)?,
            lstm: [lstm(&self.lstm[0])?, lstm(&self.lstm[1])?],
            stages: self
                .stages
                .iter()
                .map(|stage| {
                    Ok(Up {
                        up: upsample(&stage.up)?,
                        residual: stage.residual.try_map(&mut conv)?,
                    })
                })
                .collect::<Result<_, E>>()?,
            output: conv(&self.output)?,
        })
    }
}
