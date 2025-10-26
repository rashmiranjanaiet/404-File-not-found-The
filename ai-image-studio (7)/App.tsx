// FIX: Import useEffect to fix 'Cannot find name' error.
import React, { useState, useCallback, useEffect } from 'react';
import { GoogleGenAI, Modality } from "@google/genai";

// --- TYPES (from types.ts) ---
export interface ImageResult {
  id: string;
  src: string;
  prompt: string;
  mimeType: string;
}

export type AspectRatio = "1:1" | "16:9" | "9:16" | "4:3" | "3:4";

export interface GroundingSource {
  uri: string;
  title: string;
}


// --- ICONS (from components/icons/*.tsx) ---

const SparklesIcon: React.FC<React.SVGProps<SVGSVGElement>> = (props) => (
    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" {...props}>
        <path strokeLinecap="round" strokeLinejoin="round" d="M9.813 15.904 9 18.75l-.813-2.846a4.5 4.5 0 0 0-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 0 0 3.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 0 0 3.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 0 0-3.09 3.09ZM18.259 8.715 18 9.75l-.259-1.035a3.375 3.375 0 0 0-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 0 0 2.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 0 0 2.456 2.456L21.75 6l-1.035.259a3.375 3.375 0 0 0-2.456 2.456Z" />
    </svg>
);

const DownloadIcon: React.FC<React.SVGProps<SVGSVGElement>> = (props) => (
    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" {...props}>
        <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75V16.5M16.5 12 12 16.5m0 0L7.5 12m4.5 4.5V3" />
    </svg>
);

const EditIcon: React.FC<React.SVGProps<SVGSVGElement>> = (props) => (
    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" {...props}>
        <path strokeLinecap="round" strokeLinejoin="round" d="m16.862 4.487 1.687-1.688a1.875 1.875 0 1 1 2.652 2.652L10.582 16.07a4.5 4.5 0 0 1-1.897 1.13L6 18l.8-2.685a4.5 4.5 0 0 1 1.13-1.897l8.932-8.931Zm0 0L19.5 7.125M18 14v4.75A2.25 2.25 0 0 1 15.75 21H5.25A2.25 2.25 0 0 1 3 18.75V8.25A2.25 2.25 0 0 1 5.25 6H10" />
    </svg>
);


// --- GEMINI SERVICE (from services/geminiService.ts) ---

// FIX: Per coding guidelines, API key must be obtained exclusively from process.env.API_KEY.
const API_KEY = process.env.API_KEY;

if (!API_KEY) {
    console.error("API_KEY environment variable not set");
}

const ai = API_KEY ? new GoogleGenAI({ apiKey: API_KEY }) : null;

const checkApiKey = () => {
    if (!ai) {
        throw new Error("API Key is missing. Please configure your environment variables.");
    }
};

const generateImage = async (prompt: string, aspectRatio: AspectRatio): Promise<{ base64Image: string; mimeType: string; }> => {
    checkApiKey();
    try {
        const response = await ai.models.generateImages({
            model: 'imagen-4.0-generate-001',
            prompt: prompt,
            config: {
                numberOfImages: 1,
                outputMimeType: 'image/jpeg',
                aspectRatio: aspectRatio,
            },
        });

        if (response.generatedImages && response.generatedImages.length > 0) {
            const image = response.generatedImages[0];
            return {
                base64Image: image.image.imageBytes,
                mimeType: image.image.mimeType
            };
        } else {
            const feedback = (response as any).promptFeedback;
            if (feedback?.blockReason) {
                throw new Error(`Image generation failed: The prompt was blocked (${feedback.blockReason}). Please modify your prompt.`);
            }
            throw new Error("No images were generated. The prompt may have been blocked for safety reasons. Please try a different prompt.");
        }
    } catch (error) {
        console.error("Error generating image:", error);
        if (error instanceof Error) {
            throw error;
        }
        throw new Error("Failed to generate image due to an unexpected error. Please try again.");
    }
};

const fileToGenerativePart = async (file: File) => {
    const base64EncodedDataPromise = new Promise<string>((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve((reader.result as string).split(',')[1]);
        reader.readAsDataURL(file);
    });
    return {
        inlineData: { data: await base64EncodedDataPromise, mimeType: file.type },
    };
};

const editImage = async (prompt: string, imageFile: File): Promise<{ base64Image: string, mimeType: string }> => {
    checkApiKey();
    try {
        const imagePart = await fileToGenerativePart(imageFile);

        const response = await ai.models.generateContent({
            model: 'gemini-2.5-flash-image',
            contents: {
                parts: [
                    imagePart,
                    { text: prompt },
                ],
            },
            config: {
                responseModalities: [Modality.IMAGE],
            },
        });

        for (const part of response.candidates[0].content.parts) {
            if (part.inlineData) {
                return {
                    base64Image: part.inlineData.data,
                    mimeType: part.inlineData.mimeType,
                };
            }
        }
        throw new Error("No edited image was returned.");

    } catch (error) {
        console.error("Error editing image:", error);
        throw new Error("Failed to edit image. Please try again.");
    }
};

const getPromptIdeas = async (topic: string): Promise<{ suggestion: string, sources: GroundingSource[] }> => {
    checkApiKey();
    try {
        const fullPrompt = `Generate a single, highly detailed and creative image generation prompt based on the topic: "${topic}". The prompt should be descriptive and imaginative, suitable for an AI image generator.`;
        
        const response = await ai.models.generateContent({
            model: "gemini-2.5-flash",
            contents: fullPrompt,
            config: {
                tools: [{ googleSearch: {} }],
            },
        });

        const suggestion = response.text;
        const rawChunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks || [];

        const sources: GroundingSource[] = rawChunks
            .map((chunk: any) => ({
                uri: chunk.web?.uri || '',
                title: chunk.web?.title || '',
            }))
            .filter((source: GroundingSource) => source.uri && source.title);

        return { suggestion, sources };
    } catch (error) {
        console.error("Error getting prompt ideas:", error);
        throw new Error("Failed to get prompt ideas. Please try again.");
    }
};


// --- UI COMPONENTS (from components/*.tsx) ---

const Header: React.FC = () => {
    return (
        <header className="text-center">
            <div className="inline-flex items-center gap-4">
                <SparklesIcon className="w-10 h-10 text-brand-primary" />
                <h1 className="text-4xl md:text-5xl font-bold tracking-tight text-text-primary">
                    AI Image Studio
                </h1>
            </div>
            <p className="mt-4 text-lg text-text-secondary max-w-2xl mx-auto">
                Craft stunning visuals
            </p>
        </header>
    );
};

interface PromptFormProps {
    onGenerate: (prompt: string, aspectRatio: AspectRatio) => void;
    onEdit: (prompt: string) => void;
    onGetIdeas: (topic: string) => void;
    mode: 'generate' | 'edit';
    isLoading: boolean;
    promptIdeas: { suggestion: string, sources: GroundingSource[] } | null;
    cancelEdit: () => void;
    setPromptIdeas: React.Dispatch<React.SetStateAction<{ suggestion: string, sources: GroundingSource[] } | null>>;
}

const promptTemplates = [
    { name: 'Fantasy', prompt: 'An epic fantasy landscape with a dragon flying over a majestic castle, hyperrealistic, 8k, trending on artstation' },
    { name: 'Cyberpunk', prompt: 'A neon-lit cyberpunk city street at night, with flying cars and holographic ads, Blade Runner style, cinematic lighting' },
    { name: 'Nature', prompt: 'A serene and tranquil forest with sunbeams filtering through the trees, a crystal clear stream flowing, photorealistic' },
    { name: 'Abstract', prompt: 'A vibrant abstract painting with swirling colors and geometric shapes, representing the concept of chaos and order, digital art' },
];

const aspectRatios: { label: string; value: AspectRatio }[] = [
    { label: 'Square (1:1)', value: '1:1' },
    { label: 'Landscape (16:9)', value: '16:9' },
    { label: 'Portrait (9:16)', value: '9:16' },
];

const PromptForm: React.FC<PromptFormProps> = ({ onGenerate, onEdit, onGetIdeas, mode, isLoading, promptIdeas, cancelEdit, setPromptIdeas }) => {
    const [prompt, setPrompt] = useState('');
    const [aspectRatio, setAspectRatio] = useState<AspectRatio>('1:1');
    const [ideaTopic, setIdeaTopic] = useState('');

    useEffect(() => {
        if (mode === 'generate') {
            setPrompt('');
        }
    }, [mode]);

    const handleSubmit = (e: React.FormEvent) => {
        e.preventDefault();
        if (mode === 'generate') {
            onGenerate(prompt, aspectRatio);
        } else {
            onEdit(prompt);
        }
    };
    
    const handleUseSuggestion = () => {
        if (promptIdeas) {
            setPrompt(promptIdeas.suggestion);
            setPromptIdeas(null);
        }
    }

    return (
        <div className="bg-base-200 p-6 rounded-2xl shadow-lg flex flex-col gap-6">
            <h2 className="text-2xl font-bold text-center text-text-primary">
                {mode === 'generate' ? 'Create Your Vision' : 'Edit Your Image'}
            </h2>

            <form onSubmit={handleSubmit} className="flex flex-col gap-4">
                 <textarea
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    placeholder={mode === 'generate' ? 'e.g., A cute cat astronaut on the moon' : 'e.g., Add a retro filter'}
                    className="w-full p-3 bg-base-300 rounded-lg border-2 border-transparent focus:border-brand-primary focus:ring-brand-primary transition-all duration-300 resize-none h-32"
                    rows={4}
                    disabled={isLoading}
                />

                {mode === 'generate' && (
                    <>
                        <div className="flex flex-wrap gap-2">
                            <span className="text-sm font-medium text-text-secondary w-full mb-1">Quick Start:</span>
                            {promptTemplates.map(t => (
                                <button key={t.name} type="button" onClick={() => setPrompt(t.prompt)} className="px-3 py-1 bg-base-300 hover:bg-brand-primary text-sm rounded-full transition-colors" disabled={isLoading}>
                                    {t.name}
                                </button>
                            ))}
                        </div>
                        
                        <div>
                            <label className="text-sm font-medium text-text-secondary mb-2 block">Aspect Ratio</label>
                            <div className="grid grid-cols-3 gap-2">
                               {aspectRatios.map(ar => (
                                   <button key={ar.value} type="button" onClick={() => setAspectRatio(ar.value)}
                                   className={`px-3 py-2 text-sm rounded-lg transition-colors ${aspectRatio === ar.value ? 'bg-brand-primary text-white font-bold' : 'bg-base-300 hover:bg-base-100'}`} disabled={isLoading}>
                                       {ar.label}
                                   </button>
                               ))}
                            </div>
                        </div>
                    </>
                )}

                <button type="submit" className="w-full bg-brand-primary hover:bg-brand-secondary text-white font-bold py-3 px-4 rounded-lg transition-all duration-300 flex items-center justify-center gap-2 disabled:bg-base-300 disabled:cursor-not-allowed" disabled={isLoading || !prompt}>
                    {isLoading ? 'Processing...' : (mode === 'generate' ? 'Generate' : 'Apply Edit')}
                </button>
                {mode === 'edit' && (
                     <button type="button" onClick={cancelEdit} className="w-full bg-base-300 hover:bg-base-100 text-text-primary font-bold py-3 px-4 rounded-lg transition-all duration-300" disabled={isLoading}>
                        Cancel Edit
                    </button>
                )}
            </form>
            
            {mode === 'generate' && (
                <div className="border-t border-base-300 pt-6 flex flex-col gap-4">
                    <h3 className="text-lg font-semibold text-center text-text-secondary">Need Inspiration?</h3>
                    <div className="flex gap-2">
                        <input
                            type="text"
                            value={ideaTopic}
                            onChange={(e) => setIdeaTopic(e.target.value)}
                            placeholder="e.g., futuristic cities"
                            className="flex-grow p-3 bg-base-300 rounded-lg border-2 border-transparent focus:border-brand-primary focus:ring-brand-primary transition-all duration-300"
                            disabled={isLoading}
                        />
                        <button onClick={() => onGetIdeas(ideaTopic)} className="bg-brand-secondary hover:bg-brand-primary text-white p-3 rounded-lg disabled:bg-base-300" disabled={isLoading || !ideaTopic}>
                            <SparklesIcon className="w-6 h-6" />
                        </button>
                    </div>
                     {promptIdeas && (
                        <div className="bg-base-300 p-4 rounded-lg animate-fade-in">
                            <p className="text-text-secondary italic">"{promptIdeas.suggestion}"</p>
                            <button onClick={handleUseSuggestion} className="mt-3 text-sm bg-brand-primary text-white px-3 py-1 rounded-md hover:bg-brand-secondary">Use this prompt</button>
                            {promptIdeas.sources.length > 0 && (
                                <div className="mt-3 text-xs">
                                    <p className="font-bold">Sources:</p>
                                    <ul className="list-disc list-inside">
                                        {promptIdeas.sources.slice(0,3).map((source, i) => (
                                            <li key={i}><a href={source.uri} target="_blank" rel="noopener noreferrer" className="text-brand-secondary hover:underline">{source.title}</a></li>
                                        ))}
                                    </ul>
                                </div>
                            )}
                        </div>
                    )}
                </div>
            )}

        </div>
    );
};

interface ImageCardProps {
    image: ImageResult;
    onStartEdit: (image: ImageResult) => void;
    isMainDisplay?: boolean;
}

const ImageCard: React.FC<ImageCardProps> = ({ image, onStartEdit, isMainDisplay = false }) => {
    
    const handleDownload = () => {
        const link = document.createElement('a');
        link.href = image.src;
        link.download = `${image.prompt.substring(0, 30).replace(/\s/g, '_')}.jpg`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    };

    return (
        <div className={`relative group overflow-hidden rounded-lg bg-base-300 animate-fade-in ${isMainDisplay ? 'w-full' : 'aspect-square'}`}>
            <img src={image.src} alt={image.prompt} className="w-full h-full object-contain transition-transform duration-300 group-hover:scale-105" />
            <div className="absolute inset-0 bg-black bg-opacity-0 group-hover:bg-opacity-60 transition-all duration-300 flex flex-col justify-end p-4">
                <div className="opacity-0 group-hover:opacity-100 transition-opacity duration-300">
                     <p className={`text-white text-sm ${isMainDisplay ? 'md:text-base' : 'text-xs'} mb-2`}>{image.prompt}</p>
                     <div className="flex gap-2">
                        <button onClick={handleDownload} className="p-2 bg-brand-primary/80 hover:bg-brand-primary rounded-full text-white backdrop-blur-sm">
                            <DownloadIcon className="w-5 h-5" />
                        </button>
                         <button onClick={() => onStartEdit(image)} className="p-2 bg-brand-primary/80 hover:bg-brand-primary rounded-full text-white backdrop-blur-sm">
                            <EditIcon className="w-5 h-5" />
                        </button>
                    </div>
                </div>
            </div>
        </div>
    );
};

interface HistoryProps {
    history: ImageResult[];
    onStartEdit: (image: ImageResult) => void;
}

const History: React.FC<HistoryProps> = ({ history, onStartEdit }) => {
    return (
        <div className="mt-12">
            <h2 className="text-3xl font-bold mb-6 text-center">Session History</h2>
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-4">
                {history.map((image) => (
                    <ImageCard key={image.id} image={image} onStartEdit={onStartEdit} />
                ))}
            </div>
        </div>
    );
};

const Loader: React.FC = () => {
    return (
        <div className="text-center flex flex-col items-center justify-center gap-4 text-text-secondary">
            <SparklesIcon className="w-12 h-12 text-brand-primary animate-pulse-fast" />
            <p className="text-lg font-semibold">AI is creating magic...</p>
            <p className="text-sm">This can take a moment. Please be patient.</p>
        </div>
    );
};


// --- MAIN APP COMPONENT ---

const App: React.FC = () => {
    const [isLoading, setIsLoading] = useState<boolean>(false);
    const [error, setError] = useState<string | null>(null);
    const [currentImage, setCurrentImage] = useState<ImageResult | null>(null);
    const [history, setHistory] = useState<ImageResult[]>([]);
    const [mode, setMode] = useState<'generate' | 'edit'>('generate');
    const [editFile, setEditFile] = useState<File | null>(null);
    
    const [promptIdeas, setPromptIdeas] = useState<{ suggestion: string, sources: GroundingSource[] } | null>(null);
    const [isThinking, setIsThinking] = useState(false);

    const handleGenerate = useCallback(async (prompt: string, aspectRatio: AspectRatio) => {
        setIsLoading(true);
        setError(null);
        setPromptIdeas(null);
        try {
            const { base64Image, mimeType } = await generateImage(prompt, aspectRatio);
            const newImage: ImageResult = {
                id: Date.now().toString(),
                src: `data:${mimeType};base64,${base64Image}`,
                prompt,
                mimeType,
            };
            setCurrentImage(newImage);
            setHistory(prev => [newImage, ...prev]);
        } catch (e: any) {
            setError(e.message || 'An unknown error occurred.');
        } finally {
            setIsLoading(false);
        }
    }, []);

    const handleEdit = useCallback(async (prompt: string) => {
        if (!editFile) {
            setError("No image selected for editing.");
            return;
        }
        setIsLoading(true);
        setError(null);
        try {
            const { base64Image, mimeType } = await editImage(prompt, editFile);
             const newImage: ImageResult = {
                id: Date.now().toString(),
                src: `data:${mimeType};base64,${base64Image}`,
                prompt: `Edit: "${prompt}"`,
                mimeType,
            };
            setCurrentImage(newImage);
            setHistory(prev => [newImage, ...prev]);
            setMode('generate');
            setEditFile(null);
        } catch (e: any) {
            setError(e.message || 'An unknown error occurred.');
        } finally {
            setIsLoading(false);
        }
    }, [editFile]);
    
    const handleGetPromptIdeas = useCallback(async (topic: string) => {
        setIsThinking(true);
        setError(null);
        setPromptIdeas(null);
        try {
            const ideas = await getPromptIdeas(topic);
            setPromptIdeas(ideas);
        } catch (e: any) {
            setError(e.message || 'An unknown error occurred.');
        } finally {
            setIsThinking(false);
        }
    }, []);

    const startEditing = useCallback((image: ImageResult, file: File) => {
        setMode('edit');
        setCurrentImage(image);
        setEditFile(file);
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }, []);

    const cancelEdit = useCallback(() => {
        setMode('generate');
        setEditFile(null);
    }, []);
    
    const dataURLtoFile = (dataurl: string, filename: string): File => {
        const arr = dataurl.split(',');
        const mimeMatch = arr[0].match(/:(.*?);/);
        if (!mimeMatch) {
            throw new Error("Invalid data URL");
        }
        const mime = mimeMatch[1];
        const bstr = atob(arr[1]);
        let n = bstr.length;
        const u8arr = new Uint8Array(n);
        while(n--){
            u8arr[n] = bstr.charCodeAt(n);
        }
        return new File([u8arr], filename, {type:mime});
    }

    return (
        <div className="min-h-screen bg-base-100 text-text-primary font-sans">
            <main className="container mx-auto p-4 lg:p-8">
                <Header />
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 mt-8">
                    <div className="lg:col-span-4">
                         <PromptForm
                            onGenerate={handleGenerate}
                            onEdit={handleEdit}
                            onGetIdeas={handleGetPromptIdeas}
                            mode={mode}
                            isLoading={isLoading || isThinking}
                            promptIdeas={promptIdeas}
                            cancelEdit={cancelEdit}
                            setPromptIdeas={setPromptIdeas}
                        />
                    </div>
                    <div className="lg:col-span-8">
                        <div className="bg-base-200 p-4 rounded-2xl shadow-lg h-full min-h-[400px] lg:min-h-[600px] flex items-center justify-center">
                            {isLoading && <Loader />}
                            {!isLoading && error && (
                                <div className="text-center text-red-400">
                                    <h3 className="text-lg font-bold">Generation Failed</h3>
                                    <p>{error}</p>
                                </div>
                            )}
                            {!isLoading && !error && currentImage && (
                                <ImageCard
                                    image={currentImage}
                                    onStartEdit={(image) => startEditing(image, dataURLtoFile(image.src, 'edit-image.jpg'))}
                                    isMainDisplay={true}
                                />
                            )}
                            {!isLoading && !error && !currentImage && (
                                <div className="text-center text-text-secondary">
                                    <p className="text-lg">Your generated image will appear here.</p>
                                    <p>Let your creativity flow!</p>
                                </div>
                            )}
                        </div>
                    </div>
                </div>
                {history.length > 0 && <History history={history} onStartEdit={(image) => startEditing(image, dataURLtoFile(image.src, 'edit-history-image.jpg'))} />}
            </main>
        </div>
    );
};

export default App;