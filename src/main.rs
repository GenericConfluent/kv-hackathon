use std::path::PathBuf;

use clap::{Parser, Subcommand};
use polars::prelude::*;
use tch::{
    Device, Reduction,
    nn::{self, Module, OptimizerConfig},
};

#[derive(Parser)]
#[command(about)]
pub struct Cli {
    pub subcommand: Subcommand,
}

pub enum Subcommand {
    Preprocess {
        #[arg(default_value = "")]
        output: PathBuf,
    },
    Train {
        #[arg(default_value = "weights.safetensors")]
        output: PathBuf,
        epochs: usize,
    },
    Infer {
        #[arg(default_value = "weights.safetensors")]
        weights: PathBuf,
    },
}

pub struct Ctx {
    subcommand: Subcommand,
    vs: nn::VarStore,
}

impl Ctx {
    // = Troublesome features
    // Location is most properly thought of as location in space and time
    // Age is a time dependent feature.
    // Build year may be important, it can act as an enum carries some indication of.
    // = Nice Features
    //
    fn preprocess(ctx: &mut self) {
        let df: DataFrame = todo!();

        // Similarity Function ()
        // "Two things are similar if they are similar in price"
    }

    fn train(ctx: &mut self) {
        let Subcommand::Train { output, epochs } = self.subcommand else {
            unreachable!();
        };
        let net = ctx.net();
        let mut opt = nn::Adam::default().build(&ctx.vs, net);
        for i in 0..epochs {
            let loss = net.forward().mse_loss(todo!(), Reduction::Sum);
            opt.backwards_step(&loss);
            println!("epoch: {i}, MSE: {loss}");
        }
    }

    fn infer(ctx: &mut self) {
        let net = ctx.net();
    }

    fn net(ctx: &mut self) -> impl Module {
        nn::seq()
            .add(nn::linear(ctx.vs / "layer 1", 20, 40, Default::default()))
            .add_fn(|x| x.relu())
            .add(nn::linear(ctx.vs / "layer 2", 40, 2, Default::default()))
    }
}

fn main() {
    let cli = Cli::parse();
    let vs = nn::VarStore::new(Device::cuda_if_available());
    let mut ctx = Ctx {
        subcommand: cli.subcommand,
        vs,
    };
    match &mut ctx.subcommand {
        Subcommand::Preprocess { output } => ctx.preprocess(),
        Subcommand::Train { output, epochs } => ctx.train(),
        Subcommand::Infer { weights } => ctx.infer(),
    }
}
